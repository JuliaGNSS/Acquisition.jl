"""
    _precompute_signal_block_ffts!(signal_block_ffts, signal_f32, samples_per_code, num_blocks, block_size, num_coherently_integrated_code_periods, double_block_buf, fft_plan, code_doppler_shift_per_period=0.0, code_doppler_phasors=nothing)

FFT every signal double-block once per `acquire!` call, shared by all PRNs: column
`global_block_idx + 1` of `signal_block_ffts` (`(double_block_size, num_coh*num_blocks)`)
holds the FFT of the `global_block_idx`-th double-block of `signal_f32`.

A nonzero `code_doppler_shift_per_period` delays period `p` by
`p * code_doppler_shift_per_period` samples with a fractional-delay phase ramp
(`code_doppler_phasors`, cached in the plan), compensating the pass centre's code
advance on the same sample grid and PRN FFTs. Drift within a code period remains.
"""
function _precompute_signal_block_ffts!(
    signal_block_ffts::AbstractMatrix{ComplexF32},  # (double_block_size, num_coh * num_blocks) — may be one segment slice of the plan's all-segment cache
    signal_f32::Vector{ComplexF32},
    samples_per_code::Int,
    num_blocks::Int,
    block_size::Int,
    num_coherently_integrated_code_periods::Int,
    double_block_buf::Vector{ComplexF32},
    fft_plan,
    code_doppler_shift_per_period::Float64 = 0.0,
    code_doppler_phasors::Union{Nothing,Matrix{ComplexF32}} = nothing,
)
    double_block_size = 2 * block_size
    # `fft_size` >= double_block_size is the padded fast length (`_inner_fft_size`).
    # The zero pad leaves the first `block_size` correlation lags unchanged.
    fft_size = size(signal_block_ffts, 1)
    segment_length = num_coherently_integrated_code_periods * samples_per_code
    length(signal_f32) >= segment_length || throw(ArgumentError(
        "signal_f32 length $(length(signal_f32)) < num_coherently_integrated_code_periods*samples_per_code = $segment_length"))

    @inbounds for global_block_idx in 0:num_coherently_integrated_code_periods*num_blocks-1
        # The previous in-place FFT overwrote the pad tail.
        for i in double_block_size+1:fft_size
            double_block_buf[i] = zero(ComplexF32)
        end
        block_start = global_block_idx * block_size + 1
        next_start  = (global_block_idx + 1) * block_size + 1
        if next_start + block_size - 1 <= segment_length
            copyto!(double_block_buf, 1,             signal_f32, block_start, block_size)
            copyto!(double_block_buf, block_size+1,  signal_f32, next_start,  block_size)
        else
            # The last double-block wraps to the segment start.
            remaining = segment_length - (next_start - 1)
            copyto!(double_block_buf, 1,                       signal_f32, block_start, block_size)
            copyto!(double_block_buf, block_size+1,            signal_f32, next_start,  remaining)
            copyto!(double_block_buf, block_size+remaining+1,  signal_f32, 1,           block_size - remaining)
        end
        mul!(double_block_buf, fft_plan, double_block_buf)
        # Fractional delay over signed FFT frequencies.
        delay = (global_block_idx ÷ num_blocks) * code_doppler_shift_per_period
        if !iszero(delay) && code_doppler_phasors !== nothing
            period = global_block_idx ÷ num_blocks
            @simd for i in 1:fft_size÷2+1
                double_block_buf[i] *= code_doppler_phasors[i, period]
            end
            @simd for i in fft_size÷2+2:fft_size
                double_block_buf[i] *= conj(code_doppler_phasors[fft_size - i + 2, period])
            end
        elseif !iszero(delay)
            # Reference form for direct kernel callers without a plan cache.
            phase_step = cis(-2π * delay / fft_size)
            phase = 1.0 + 0.0im
            for i in 1:fft_size÷2+1
                double_block_buf[i] *= ComplexF32(phase)
                phase *= phase_step
            end
            phase = cis(2π * (fft_size - (fft_size ÷ 2 + 1)) * delay / fft_size)
            for i in fft_size÷2+2:fft_size
                double_block_buf[i] *= ComplexF32(phase)
                phase *= phase_step
            end
        end
        copyto!(signal_block_ffts, global_block_idx * fft_size + 1,
                double_block_buf, 1, fft_size)
    end
    return signal_block_ffts
end

"""
    _build_coherent_integration_matrix!(coherent_integration_matrix, signal_block_ffts, prn_conj_fft_matrix, samples_per_code, num_blocks, block_size, num_coherently_integrated_code_periods, corr_buf, bfft_plan)

Fill `coherent_integration_matrix` (`(num_coherently_integrated_code_periods*num_blocks,
samples_per_code)`) with double-block correlations of the precomputed signal-block FFTs
([`_precompute_signal_block_ffts!`](@ref)). Test reference: production builds one
column-block tile at a time ([`_build_coherent_tile!`](@ref)).

## Structure

The coherent integration matrix is partitioned into `num_blocks` column blocks of `block_size` columns each.
Column block `r` (columns `r*block_size+1 .. (r+1)*block_size`) is filled by correlating each
signal double-block `k` with PRN sub-block `(k + r) mod num_blocks`:

    coherent_integration_matrix[p*num_blocks + k + 1, r*block_size+1 : (r+1)*block_size] =
        IFFT( signal_block_ffts[:, p*num_blocks+k+1] * conj(FFT(prn_sub_block_{(k+r) mod num_blocks})) )[1:block_size]

For the true delay `tau_samples = k_true*block_size + fine`, every signal block peaks at
lag `fine` with full amplitude in column block `r = (num_blocks - k_true) mod num_blocks`,
so all `num_blocks` rows of a code period add coherently to the full-code gain.

## Delay recovery

After the column-wise FFT (`_accumulate_noncoherent_integration_pilot!` or `_sign_search_tile_power!`), the peak
column index `pc` (0-indexed) satisfies:

    tau_samples = (num_blocks - pc ÷ block_size) mod num_blocks * block_size + pc mod block_size
"""
function _build_coherent_integration_matrix!(
    coherent_integration_matrix::AbstractMatrix{ComplexF32},
    signal_block_ffts::AbstractMatrix{ComplexF32},  # (double_block_size, num_coh*num_blocks) — precomputed
    prn_conj_fft_matrix::Matrix{ComplexF32},  # (double_block_size, num_blocks), already conjugated
    samples_per_code::Int,
    num_blocks::Int,
    block_size::Int,
    num_coherently_integrated_code_periods::Int,
    corr_buf::Vector{ComplexF32},
    bfft_plan,
)
    for col_block_idx in 0:num_blocks-1
        col_start = col_block_idx * block_size + 1
        tile = view(coherent_integration_matrix, :, col_start:col_start + block_size - 1)
        _build_coherent_tile!(tile, signal_block_ffts, prn_conj_fft_matrix,
            col_block_idx, num_blocks, block_size,
            num_coherently_integrated_code_periods, corr_buf, bfft_plan)
    end
    return coherent_integration_matrix
end

"""
    _build_coherent_tile!(tile, signal_block_ffts, prn_conj_fft_matrix, col_block_idx,
                          num_blocks, block_size, num_coherently_integrated_code_periods,
                          corr_buf, bfft_plan)

Fill `tile` (`(num_coh*num_blocks, block_size)`) with column block `col_block_idx`
(0-based) of the coherent integration matrix: row `global_block_idx + 1` holds the
first `block_size` lags of signal double-block `global_block_idx` correlated with PRN
sub-block `(block_idx + col_block_idx) mod num_blocks` (see
[`_build_coherent_integration_matrix!`](@ref) for structure and delay recovery).

The unit of work of the tiled pipeline: every consumer is column-oriented, so each tile
is built, reduced and overwritten. It is `num_blocks`× smaller than the full matrix and
typically L2-resident, sparing the column FFTs a DRAM round-trip.
"""
function _build_coherent_tile!(
    tile::AbstractMatrix{ComplexF32},         # (num_coh*num_blocks, block_size)
    signal_block_ffts::AbstractMatrix{ComplexF32},  # (double_block_size, num_coh*num_blocks) — precomputed
    prn_conj_fft_matrix::Matrix{ComplexF32},  # (double_block_size, num_blocks), already conjugated
    col_block_idx::Int,                       # 0-based column block index
    num_blocks::Int,
    block_size::Int,
    num_coherently_integrated_code_periods::Int,
    corr_buf::Vector{ComplexF32},
    bfft_plan,
)
    # Normalise by the padded IFFT length, which gives the unpadded correlation values.
    inv_fft_size = 1f0 / length(corr_buf)

    # No fill!: every cell of `tile` is written exactly once.
    for code_period_idx in 0:num_coherently_integrated_code_periods-1
        for block_idx in 0:num_blocks-1
            global_block_idx = code_period_idx * num_blocks + block_idx   # 0-based
            sig_fft_col = view(signal_block_ffts, :, global_block_idx + 1)
            prn_block = mod(block_idx + col_block_idx, num_blocks)

            corr_buf .= sig_fft_col .* view(prn_conj_fft_matrix, :, prn_block + 1)

            mul!(corr_buf, bfft_plan, corr_buf)
            row = global_block_idx + 1
            tile[row, 1:block_size] .= view(corr_buf, 1:block_size) .* inv_fft_size
        end
    end
    return tile
end

"""
    _build_coherent_tile_t!(tile_t, signal_block_ffts, prn_conj_fft_matrix, col_block_idx, num_blocks, block_size, num_coherently_integrated_code_periods, corr_buf, bfft_plan)

[`_build_coherent_tile!`](@ref) transposed: `tile_t` is `(block_size, num_doppler_bins)`,
column `m` holding double block `m - 1`, so each IFFT result is a contiguous write. The
simple path follows with a Doppler FFT along dim 2 ([`_build_doppler_tile_t!`](@ref)); the
sign search first sign-modulates the Doppler axis ([`_sign_search_tile_power!`](@ref)).
"""
function _build_coherent_tile_t!(
    tile_t::AbstractMatrix{ComplexF32},       # (block_size, num_coh*num_blocks)
    signal_block_ffts::AbstractMatrix{ComplexF32},
    prn_conj_fft_matrix::Matrix{ComplexF32},
    col_block_idx::Int,
    num_blocks::Int,
    block_size::Int,
    num_coherently_integrated_code_periods::Int,
    corr_buf::Vector{ComplexF32},
    bfft_plan,
)
    inv_fft_size = 1f0 / length(corr_buf)
    for code_period_idx in 0:num_coherently_integrated_code_periods-1
        for block_idx in 0:num_blocks-1
            global_block_idx = code_period_idx * num_blocks + block_idx   # 0-based
            prn_block = mod(block_idx + col_block_idx, num_blocks)
            corr_buf .= view(signal_block_ffts, :, global_block_idx + 1) .*
                        view(prn_conj_fft_matrix, :, prn_block + 1)
            mul!(corr_buf, bfft_plan, corr_buf)
            col = global_block_idx + 1
            @inbounds @simd for i in 1:block_size
                tile_t[i, col] = corr_buf[i] * inv_fft_size
            end
        end
    end
    return tile_t
end

"""
    _build_doppler_tile_t!(tile_t, signal_block_ffts, prn_conj_fft_matrix, col_block_idx, num_blocks, block_size, num_coherently_integrated_code_periods, corr_buf, bfft_plan, doppler_fft_plan)

Simple-path tile: [`_build_coherent_tile_t!`](@ref) then the Doppler FFT along dim 2,
so column `r` of `tile_t` holds raw Doppler bin `r`. Batched over contiguous
`block_size`-long vectors it vectorises across code phases; with FFTL this beats both a
batched dim-1 FFT and per-column FFTs of the `(num_doppler_bins, block_size)` layout at
every tile shape.
"""
function _build_doppler_tile_t!(
    tile_t::AbstractMatrix{ComplexF32},       # (block_size, num_coh*num_blocks)
    signal_block_ffts::AbstractMatrix{ComplexF32},
    prn_conj_fft_matrix::Matrix{ComplexF32},
    col_block_idx::Int,
    num_blocks::Int,
    block_size::Int,
    num_coherently_integrated_code_periods::Int,
    corr_buf::Vector{ComplexF32},
    bfft_plan,
    doppler_fft_plan,
)
    _build_coherent_tile_t!(tile_t, signal_block_ffts, prn_conj_fft_matrix,
        col_block_idx, num_blocks, block_size,
        num_coherently_integrated_code_periods, corr_buf, bfft_plan)
    mul!(tile_t, doppler_fft_plan, tile_t)
    return tile_t
end

# Raw (FFT-order) Doppler bin feeding sorted (fftshifted) row `dst`:
# sorted rows 1..shift come from raw bins front+1..N, rows shift+1..N from 1..front.
@inline _raw_doppler_bin(dst::Int, shift::Int, front::Int) =
    dst <= shift ? dst + front : dst - shift

# Power of a Doppler-domain tile cell: complex (`abs2`) or already power.
@inline _cell_power(x::ComplexF32) = abs2(x)
@inline _cell_power(x::Float32) = x

# Signal-independent code-Doppler phase factors, one column per code period ≥ 1,
# shared by its blocks, every non-coherent step and `acquire!` call. Only nonnegative
# FFT frequencies are stored; negative ones use the conjugates.
function _code_doppler_phasors(fft_size::Int, num_periods::Int, shift::Float64)
    (iszero(shift) || num_periods <= 1) && return nothing
    phasors = Matrix{ComplexF32}(undef, fft_size ÷ 2 + 1, num_periods - 1)
    for period in 1:num_periods-1
        phase_step = cis(-2π * period * shift / fft_size)
        phase = 1.0 + 0.0im
        @inbounds for i in axes(phasors, 1)
            phasors[i, period] = ComplexF32(phase)
            phase *= phase_step
        end
    end
    return phasors
end

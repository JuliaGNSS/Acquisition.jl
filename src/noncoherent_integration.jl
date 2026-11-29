# The FM-DBZP reduction stage. Production is tiled: the per-PRN driver
# (`_accumulate_prn_step_tiled!` at N_nc > 1, `_acquire_prn_streamed!` at N_nc == 1)
# builds and reduces one (num_doppler_bins, block_size) column-block tile of the
# coherent integration surface at a time, so no per-thread buffer scales with
# `samples_per_code`. Kernels come in two granularities:
#
#   - tile consumers (`_accumulate_power_tile_t!` for the simple path,
#     `_sign_search_tile_power!` for every sign search) — the production hot path;
#   - full-matrix, column-by-column references (`_sign_search_reference_step!`,
#     `_sign_search_step_with_rotations!`, `_accumulate_noncoherent_integration_step!`)
#     for the tests' kernel-parity checks only; they allocate per call.
#     `_rotation_column!` (sub-block FFTs combined with phase-ramped patterns) is an
#     independent algorithm for the rotation search.

"""
    _accumulate_noncoherent_integration_pilot!(noncoherent_integration_matrix, coherent_integration_matrix, col_buf, col_fft_plan, samples_per_code)

Test reference of the pilot path (`num_bits = 1`, no sign search): accumulates the
column FFTs' `|·|²` into `noncoherent_integration_matrix`
(`(num_doppler_bins, samples_per_code)`) in raw FFT-bin row order.
"""
function _accumulate_noncoherent_integration_pilot!(
    noncoherent_integration_matrix::Matrix{Float32},
    coherent_integration_matrix::Matrix{ComplexF32},
    col_buf::Vector{ComplexF32},
    col_fft_plan,
    samples_per_code::Int,
)
    num_doppler_bins = size(coherent_integration_matrix, 1)
    for col_idx in 1:samples_per_code
        copyto!(col_buf, 1, coherent_integration_matrix, (col_idx - 1) * num_doppler_bins + 1, num_doppler_bins)
        mul!(col_buf, col_fft_plan, col_buf)
        @inbounds for doppler_bin in 1:num_doppler_bins
            noncoherent_integration_matrix[doppler_bin, col_idx] += abs2(col_buf[doppler_bin])
        end
    end
end

"""
    _rotation_column!(stage, cim, src_col, cp_col, col_buf, combine_buf_re, combine_buf_im,
                      col_fft_plan, num_doppler_bins, num_coh_periods, num_bit_combos,
                      num_blocks, block_size, row_offset, sub_block_ffts,
                      tiled_phase_patterns_re, tiled_phase_patterns_im, use_max)

Test-only, per-column core of [`_sign_search_step_with_rotations!`](@ref) (see there for
the algorithm); production uses [`_sign_search_tile_power!`](@ref). Combines one
sub-block FFT per coherent period of column `src_col` of `cim` with the pre-tiled
phasors and writes each pattern's `|·|²` into its rotation's column of `stage`
(`(num_doppler_bins, ≥ num_rotations)`), in sorted-Doppler row order.

`cp_col` is the 1-based code-phase column (`1:samples_per_code`) of `src_col`, which
sets the block alignment. With `use_max = false` each cell is a plain SIMD store;
otherwise patterns max-reduce into `stage`, which the caller zeroes once per column.
"""
function _rotation_column!(
    stage::AbstractMatrix{Float32},          # (num_doppler_bins, ≥ num_rotation_blocks)
    cim::AbstractMatrix{ComplexF32},
    src_col::Int,
    cp_col::Int,
    col_buf::Vector{ComplexF32},
    combine_buf_re::Vector{Float32},
    combine_buf_im::Vector{Float32},
    col_fft_plan,
    num_doppler_bins::Int,
    num_coh_periods::Int,
    num_bit_combos::Int,
    num_blocks::Int,
    block_size::Int,
    row_offset::Int,
    sub_block_ffts::Matrix{ComplexF32},
    tiled_phase_patterns_re::Array{Float32,3},
    tiled_phase_patterns_im::Array{Float32,3},
    use_max::Bool,
)
    num_sign_patterns = size(tiled_phase_patterns_re, 3)
    half_block = block_size >> 1

    # Per-column block alignment (see `_sign_search_step_with_rotations!`): four
    # integer ops that recover ~6 dB at the worst code phase.
    pc = cp_col - 1
    wrap_sample = ((num_blocks - div(pc, block_size)) % num_blocks) * block_size + (pc % block_size)
    col_row_offset = div(wrap_sample + half_block, block_size) % num_blocks
    eff_row_offset = (row_offset + col_row_offset) % num_doppler_bins

    for k in 0:num_coh_periods-1
        fill!(col_buf, zero(ComplexF32))
        for sub_row in 0:num_blocks-1
            src_row = ((eff_row_offset + k * num_blocks + sub_row) % num_doppler_bins) + 1
            col_buf[sub_row + 1] = cim[src_row, src_col]
        end
        mul!(col_buf, col_fft_plan, col_buf)
        sub_block_ffts[:, k + 1] .= col_buf   # raw FFT order
    end

    # The complex MAC is split into four real `muladd`s so the inner loop packs into
    # Float32 SIMD lanes (~3× faster than ComplexF32 storage). fftshift folds into
    # the write as two contiguous half-loops: raw bin ω ≤ half goes to row ω+half,
    # the rest to ω-half.
    half = num_doppler_bins ÷ 2
    for q in 1:num_sign_patterns
        fill!(combine_buf_re, 0f0)
        fill!(combine_buf_im, 0f0)
        for p in 1:num_coh_periods
            @inbounds @simd for ω in 1:num_doppler_bins
                ar = tiled_phase_patterns_re[ω, p, q]
                ai = tiled_phase_patterns_im[ω, p, q]
                br, bi = reim(sub_block_ffts[ω, p])
                combine_buf_re[ω] = muladd(ar, br, muladd(-ai, bi, combine_buf_re[ω]))
                combine_buf_im[ω] = muladd(ar, bi, muladd( ai, br, combine_buf_im[ω]))
            end
        end
        # Patterns are rotation-major, bit-minor (see `sign_patterns`). Each rotation
        # gets its own stage column; bit polarities sharing a rotation are a nuisance
        # and max-reduce. The max does not vectorise, so the common `use_max == false`
        # case (cells never collide) uses a plain SIMD store.
        rotation_idx = (q - 1) ÷ num_bit_combos
        dst_col = rotation_idx + 1
        if !use_max
            @inbounds @simd for ω in 1:half
                stage[ω + half, dst_col] =
                    muladd(combine_buf_re[ω], combine_buf_re[ω],
                           combine_buf_im[ω] * combine_buf_im[ω])
            end
            @inbounds @simd for ω in half+1:num_doppler_bins
                stage[ω - half, dst_col] =
                    muladd(combine_buf_re[ω], combine_buf_re[ω],
                           combine_buf_im[ω] * combine_buf_im[ω])
            end
        else
            @inbounds for ω in 1:half
                cell_power = muladd(combine_buf_re[ω], combine_buf_re[ω],
                                    combine_buf_im[ω] * combine_buf_im[ω])
                dst = ω + half
                if cell_power > stage[dst, dst_col]
                    stage[dst, dst_col] = cell_power
                end
            end
            @inbounds for ω in half+1:num_doppler_bins
                cell_power = muladd(combine_buf_re[ω], combine_buf_re[ω],
                                    combine_buf_im[ω] * combine_buf_im[ω])
                dst = ω - half
                if cell_power > stage[dst, dst_col]
                    stage[dst, dst_col] = cell_power
                end
            end
        end
    end
    return stage
end

"""
    _sign_search_step_with_rotations!(noncoherent_integration_buf, coherent_integration_matrix, col_buf,
                                      combine_buf_re, combine_buf_im, col_fft_plan,
                                      samples_per_code, num_doppler_bins, num_coh_periods, num_bit_combos,
                                      num_blocks, block_size, row_offset, sub_block_ffts,
                                      tiled_phase_patterns_re, tiled_phase_patterns_im)

Test reference of the secondary-code rotation search for one bit-edge alignment, over a
fully materialised coherent integration matrix. Splits each column into `num_coh_periods`
sub-blocks of `num_blocks` rows (one per coherent code period), FFTs each, and writes
`|Σ_p tiled_phase_patterns[ω, p, q] · sub_block_FFT_p[ω]|²` into
`noncoherent_integration_buf`.

The `num_sign_patterns` patterns are `num_secondary_rotations` rotations × `num_bit_combos
= 2^(num_bits−1)` bit polarities (rotation-major, bit-minor; see [`sign_patterns`](@ref)).
Each rotation gets its own `samples_per_code`-wide cp slice, into which its polarities
max-reduce, so the buffer's cp axis must be at least
`(num_sign_patterns ÷ num_bit_combos) * samples_per_code` wide. Bits enter as aligned
whole bits only (`row_offset` shifts them cyclically), whereas production searches linear
segments ([`_fill_hypothesis_signs!`](@ref)), so this matches production only for
one-pattern-per-rotation searches.

## Inter-sub-block phase ramp (LongL5I equivalence)

The patterns carry the inter-sub-block DFT phase ramp of
[`combined_phase_patterns`](@ref), which makes the combination a full
length-`num_doppler_bins` column FFT: the LongL5I full-FFT sensitivity (≈5 dB more than a
±1 combine). `tiled_phase_patterns_re/im[ω, p, q]` are those phasors tiled along ω and
split into Float32 real/imag arrays ([`tile_phase_patterns`](@ref)): complex MACs pack
better into Float32 SIMD than as ComplexF32, so this costs no more than a ±1 ComplexF32
combine. `combine_buf_re/im` are length-`num_doppler_bins` Float32 scratch vectors
holding the split per-ω accumulator.

## Per-column block alignment

A fixed sub-block partition maps one NH10 chip to one sub-block only at
`code_phase == 0`. Elsewhere the primary-code wrap falls inside a sub-block, which then
mixes two NH10 chips that no ±1 hypothesis matches — up to ~6.5 dB lost at a wrap
mid-block. The wrap sample of column `c` is
`W(c) = _fmdbzp_column_to_tau(c-1, num_blocks, block_size)`, so the row shift
`s(c) = round(W(c)/block_size) mod num_blocks` snaps the sub-blocks to the nearest NH10
chip boundary, leaving at most half a block (≈ `1/(2*num_blocks)` code period) of
misalignment. The shift is the same for every sub-block of the column, so its phase
factor drops out of `|·|²`.

`sub_block_ffts` must have at least `num_coh_periods` columns. Delegates to
[`_rotation_column!`](@ref) column by column.
"""
function _sign_search_step_with_rotations!(
    noncoherent_integration_buf::Matrix{Float32},
    coherent_integration_matrix::Matrix{ComplexF32},
    col_buf::Vector{ComplexF32},
    combine_buf_re::Vector{Float32},
    combine_buf_im::Vector{Float32},
    col_fft_plan,
    samples_per_code::Int,
    num_doppler_bins::Int,
    num_coh_periods::Int,
    num_bit_combos::Int,
    num_blocks::Int,
    block_size::Int,
    row_offset::Int,
    sub_block_ffts::Matrix{ComplexF32},
    tiled_phase_patterns_re::Array{Float32,3},
    tiled_phase_patterns_im::Array{Float32,3},
)
    num_sign_patterns = size(tiled_phase_patterns_re, 3)
    num_bit_combos >= 1 || throw(ArgumentError("num_bit_combos must be >= 1, got $num_bit_combos"))
    num_sign_patterns % num_bit_combos == 0 || throw(ArgumentError(
        "num_sign_patterns=$num_sign_patterns must be a multiple of num_bit_combos=$num_bit_combos"))
    num_rotation_blocks = num_sign_patterns ÷ num_bit_combos
    size(noncoherent_integration_buf, 2) >= num_rotation_blocks * samples_per_code || throw(ArgumentError(
        "noncoherent_integration_buf has $(size(noncoherent_integration_buf, 2)) cp columns, " *
        "need num_rotation_blocks*samples_per_code=$(num_rotation_blocks * samples_per_code) " *
        "(num_sign_patterns=$num_sign_patterns ÷ num_bit_combos=$num_bit_combos rotations × samples_per_code=$samples_per_code)"))
    size(tiled_phase_patterns_re, 1) == num_doppler_bins || throw(ArgumentError(
        "tiled_phase_patterns_re has $(size(tiled_phase_patterns_re, 1)) rows, expected num_doppler_bins=$num_doppler_bins"))
    size(tiled_phase_patterns_re, 2) == num_coh_periods || throw(ArgumentError(
        "tiled_phase_patterns_re has $(size(tiled_phase_patterns_re, 2)) sub-block columns, expected num_coh_periods=$num_coh_periods"))
    size(tiled_phase_patterns_im) == size(tiled_phase_patterns_re) || throw(ArgumentError(
        "tiled_phase_patterns_im shape $(size(tiled_phase_patterns_im)) ≠ tiled_phase_patterns_re shape $(size(tiled_phase_patterns_re))"))
    length(combine_buf_re) == num_doppler_bins && length(combine_buf_im) == num_doppler_bins ||
        throw(ArgumentError("combine_buf_re/im must each have length num_doppler_bins=$num_doppler_bins"))
    for col_idx in 1:samples_per_code
        stage = view(noncoherent_integration_buf, :,
            range(col_idx, step = samples_per_code, length = num_rotation_blocks))
        _rotation_column!(stage, coherent_integration_matrix, col_idx, col_idx,
            col_buf, combine_buf_re, combine_buf_im, col_fft_plan,
            num_doppler_bins, num_coh_periods, num_bit_combos,
            num_blocks, block_size, row_offset, sub_block_ffts,
            tiled_phase_patterns_re, tiled_phase_patterns_im,
            num_bit_combos > 1)
    end
end

"""
    _apply_code_drift!(noncoherent_integration_buf, plan, accumulation_step_index)

Circularly shift each sorted-Doppler row `w` of `noncoherent_integration_buf` by
`S_CD[w]` samples to correct the code-phase walk-off caused by carrier Doppler:
`S_CD[w] = round(doppler_hz[w] * accumulation_step_index * T_coherent * sampling_frequency_hz / center_frequency_hz)`,
with `accumulation_step_index` the 0-based non-coherent step.

Test reference only; production folds the shift into the destination scatter
(`_accumulate_power_tile_t!`, the fused drift pilot kernels).
"""
function _apply_code_drift!(noncoherent_integration_buf::Matrix{Float32}, plan::AcquisitionPlan, accumulation_step_index::Int)
    accumulation_step_index == 0 && return  # no drift on first step
    num_doppler_bins = size(noncoherent_integration_buf, 1)
    sampling_frequency_hz = ustrip(Hz, plan.sampling_frequency)
    center_frequency_hz = ustrip(Hz, get_center_frequency(plan.signal))
    coherent_duration_s = plan.num_coherently_integrated_code_periods * plan.samples_per_code / sampling_frequency_hz
    # The shift wraps inside each rotation's `samples_per_code`-wide block, never
    # across blocks, which would mix hypotheses.
    samples_per_code = plan.samples_per_code
    num_rotation_blocks = size(noncoherent_integration_buf, 2) ÷ samples_per_code
    row_buf = zeros(Float32, samples_per_code)
    row_shift_buf = zeros(Float32, samples_per_code)
    for doppler_row in 1:num_doppler_bins
        doppler_hz = ustrip(Hz, plan.doppler_bins[doppler_row])
        shift = round(Int, doppler_hz * accumulation_step_index * coherent_duration_s * sampling_frequency_hz / center_frequency_hz)
        shift == 0 && continue
        for r in 0:num_rotation_blocks-1
            base = r * samples_per_code
            row_buf .= view(noncoherent_integration_buf, doppler_row, (base+1):(base+samples_per_code))
            circshift!(row_shift_buf, row_buf, shift)
            view(noncoherent_integration_buf, doppler_row, (base+1):(base+samples_per_code)) .= row_shift_buf
        end
    end
end

# Per-column FFT, then `|x|²` accumulated into `accumulator` at the fftshifted row,
# as two contiguous SIMD loops (rotation by `N ÷ 2` rows). `dest_col_offset` places a
# column-block tile `cim` at its global code phases. Valid only when every row's code
# drift rounds to zero.
function _accumulate_fftshifted_power_pilot!(
    accumulator::Matrix{Float32},
    cim::Matrix{ComplexF32},
    col_buf::Vector{ComplexF32},
    col_fft_plan,
    samples_per_code::Int,
    num_doppler_bins::Int,
    dest_col_offset::Int = 0,
)
    shift = num_doppler_bins ÷ 2
    front = num_doppler_bins - shift
    @inbounds for src_col in 1:size(cim, 2)
        copyto!(col_buf, 1, cim, (src_col - 1) * num_doppler_bins + 1, num_doppler_bins)
        mul!(col_buf, col_fft_plan, col_buf)
        dst_col = dest_col_offset + src_col
        @simd for doppler_bin in 1:front
            accumulator[doppler_bin + shift, dst_col] += abs2(col_buf[doppler_bin])
        end
        @simd for doppler_bin in 1:shift
            accumulator[doppler_bin, dst_col] += abs2(col_buf[doppler_bin + front])
        end
    end
end

# As above, with the per-row code-drift column shift folded into the same pass (#62).
# `code_drift_shifts` is indexed by sorted-Doppler row and normalised to
# `[0, samples_per_code)` (a conditional subtract replaces `mod`). Raw bin `r` takes the
# drift of its destination row `fftshift_perm[r]`, not of row `r` (#74). The caller
# uses the non-drift kernel when every drift rounds to 0, as at L1CA / 5 MHz /
# N_coh=1 for every step up to N_nc≈8.
function _accumulate_fftshifted_power_drift_pilot!(
    accumulator::Matrix{Float32},
    cim::Matrix{ComplexF32},
    col_buf::Vector{ComplexF32},
    col_fft_plan,
    samples_per_code::Int,
    num_doppler_bins::Int,
    fftshift_perm::Vector{Int},
    code_drift_shifts::Vector{Int},
    dest_col_offset::Int = 0,
)
    @inbounds for src_col in 1:size(cim, 2)
        copyto!(col_buf, 1, cim, (src_col - 1) * num_doppler_bins + 1, num_doppler_bins)
        mul!(col_buf, col_fft_plan, col_buf)
        c_minus_1 = dest_col_offset + src_col - 1
        for r in 1:num_doppler_bins
            dst_row = fftshift_perm[r]
            sum = c_minus_1 + code_drift_shifts[dst_row]
            dst_col = (sum >= samples_per_code ? sum - samples_per_code : sum) + 1
            accumulator[dst_row, dst_col] += abs2(col_buf[r])
        end
    end
end

# Fill `shifts[i]` with the code-drift shift of `_apply_code_drift!`, normalised to
# `[0, samples_per_code)`, for stitched row `rows.dest_offset + i` (its global
# Doppler, not the offset from the pass centre). Returns whether any shift is
# non-zero, selecting the drift-folded kernels over the cheaper non-drift ones.
function _fill_code_drift_shifts!(shifts::Vector{Int}, plan::AcquisitionPlan,
                                  accumulation_step_index::Int, rows::PassRows)
    if accumulation_step_index == 0
        fill!(shifts, 0)
        return false
    end
    sampling_frequency_hz = ustrip(Hz, plan.sampling_frequency)
    center_frequency_hz = ustrip(Hz, get_center_frequency(plan.signal))
    coherent_duration_s = plan.num_coherently_integrated_code_periods * plan.samples_per_code / sampling_frequency_hz
    samples_per_code = plan.samples_per_code
    has_drift = false
    @inbounds for r in 1:length(shifts)
        doppler_hz = ustrip(Hz, plan.doppler_bins[rows.dest_offset + r])
        raw = round(Int, doppler_hz * accumulation_step_index * coherent_duration_s * sampling_frequency_hz / center_frequency_hz)
        if raw != 0
            has_drift = true
        end
        shifts[r] = mod(raw, samples_per_code)
    end
    return has_drift
end

# Accumulate `src` into `dst` with the fftshift row permutation: a SIMD half swap
# for even `num_doppler_bins` (the practical case), an indexed scatter for odd.
function _scatter_fftshift_accumulate!(dst::Matrix{Float32}, src::Matrix{Float32}, fftshift_perm::Vector{Int}, samples_per_code::Int)
    num_doppler_bins = size(src, 1)
    if iseven(num_doppler_bins)
        half = num_doppler_bins ÷ 2
        @inbounds for c in 1:samples_per_code
            @simd for r in 1:half
                dst[r, c]        += src[r + half, c]
            end
            @simd for r in 1:half
                dst[r + half, c] += src[r, c]
            end
        end
    else
        @inbounds for c in 1:samples_per_code
            for r in 1:num_doppler_bins
                dst[fftshift_perm[r], c] += src[r, c]
            end
        end
    end
    return dst
end

@inline _rotation_search_active(plan::AcquisitionPlan) =
    plan.num_secondary_rotations > 1 && plan.num_coherently_integrated_code_periods > 1

const _EMPTY_SIGN_PATTERNS = Matrix{Float32}(undef, 0, 0)

# Pilot path: no sign search at all, one Doppler FFT per tile. Every other plan
# runs the sign-search tile kernel `_sign_search_tile_power!` (with
# `plan.num_secondary_rotations == 1` when there is no rotation search).
@inline _simple_path_active(plan::AcquisitionPlan) =
    plan.num_bits == 1 && plan.bit_edge_search_steps == 1 &&
    !_rotation_search_active(plan)

# Build tile `col_block_idx` into `scratch.coherent_tile_t`: Doppler-transformed on
# the pilot path, before the Doppler FFT on the sign-search path, where each
# hypothesis transforms its own sign-modulated copy (`_sign_search_tile_power!`).
function _build_search_tile_t!(
    scratch,
    signal_block_ffts::AbstractMatrix{ComplexF32},
    prn_conj_fft,
    col_block_idx::Int,
    plan::AcquisitionPlan,
    simple_path::Bool,
)
    tile_t = scratch.coherent_tile_t
    if simple_path
        _build_doppler_tile_t!(tile_t, signal_block_ffts, prn_conj_fft,
            col_block_idx, plan.num_blocks, plan.block_size,
            plan.num_coherently_integrated_code_periods,
            scratch.corr_buf, scratch.double_block_bfft_plan,
            scratch.doppler_fft_plan)
    else
        _build_coherent_tile_t!(tile_t, signal_block_ffts, prn_conj_fft,
            col_block_idx, plan.num_blocks, plan.block_size,
            plan.num_coherently_integrated_code_periods,
            scratch.corr_buf, scratch.double_block_bfft_plan)
    end
    return tile_t
end

# Number of `samples_per_code`-wide slices of the effective code-phase axis: one
# per secondary-code rotation on the rotation search, one otherwise.
@inline _num_search_slices(plan::AcquisitionPlan) =
    _rotation_search_active(plan) ? plan.num_secondary_rotations : 1

# Doppler-domain tile, in raw bin order, of slice `slice_idx` (0-based) of the
# tile built by `_build_search_tile_t!`: the tile itself on the pilot path,
# rotation `slice_idx`'s max-reduced power on the sign-search path.
@inline _slice_power_tile!(scratch, tile_t::Matrix{ComplexF32}, patterns::Matrix{Float32},
    slice_idx::Int, col_block_idx::Int, plan::AcquisitionPlan, simple_path::Bool) =
    simple_path ? tile_t :
    _sign_search_tile_power!(scratch, tile_t, patterns, slice_idx, col_block_idx, plan)

"""
    _sign_search_tile_power!(scratch, tile_t, patterns, rotation_idx, col_block_idx, plan)

Sign search for one column-block tile and one secondary-code rotation: the max over
the Doppler-domain `|·|²` of every sign hypothesis of rotation `rotation_idx` (bit
polarities at every bit-edge alignment, see [`_fill_hypothesis_signs!`](@ref)).
`patterns` is `(num_coh_periods, num_rotations)` (see [`sign_patterns`](@ref)), a
single all-`+1` column without a rotation search. `tile_t` is the transposed
`(block_size, num_doppler_bins)` coherent tile before the Doppler FFT
([`_build_coherent_tile_t!`](@ref)) and is left untouched.

Returns a `(block_size, num_doppler_bins)` matrix in raw Doppler-bin order:
`scratch.modulated_tile` (complex; power is `abs2`) for a single hypothesis, else
`scratch.hypothesis_power`.

## Algorithm

The per-column reference kernel ([`_rotation_column!`](@ref)) combines one
zero-padded sub-block FFT per coherent period with the phase-ramped patterns of
[`combined_phase_patterns`](@ref). That combination is an expanded form of a
single length-`N = num_doppler_bins` FFT of the sign-modulated column:

    combine_q[ω] = Σ_k Σ_s sign_q[k] · e^{-2πi(k·nb+s)ω/N} · y[k·nb+s] = FFT_N(sign_q ⊙ y)[ω]
    y[n] = x[(off + n) mod N]          # column, cyclically shifted by its row offset

with `nb = num_blocks` and `sign_q[k]` the pattern's sign in coherent period
`k`. Only `|·|²` is used, so the cyclic shift folds into the sign vector:

    |combine_q[ω]|² = |FFT_N(x ⊙ ŝ_q)[ω]|²,   ŝ_q[m] = sign_q[((m - off) mod N) ÷ nb]

`off` is the per-column block alignment of [`_sign_search_step_with_rotations!`](@ref),
which takes two values on two contiguous code-phase ranges of a tile
(`_tile_row_offsets`). So each hypothesis is one sign-modulated copy of the tile and one
dim-2 Doppler FFT across code phases, the same transform as the simple path.

## Bits

At each bit-edge alignment the window splits into bit segments (`_edge_alignment`) of
unknown sign. With at least twice as many sign combinations as segments, each segment is
transformed once instead and the combinations are enumerated in Gray-code order, one
complex add per cell each.
"""
function _sign_search_tile_power!(
    scratch,
    tile_t::Matrix{ComplexF32},
    patterns::Matrix{Float32},                # (num_coh_periods, num_rotations)
    rotation_idx::Int,                        # 0-based
    col_block_idx::Int,                       # 0-based
    plan::AcquisitionPlan,
)
    block_size, num_doppler_bins = size(tile_t)
    layout = _sign_search_layout(plan)
    modulated_tile = scratch.modulated_tile
    power = scratch.hypothesis_power
    sign_lo = view(scratch.row_signs, :, 1)
    sign_hi = view(scratch.row_signs, :, 2)
    off_lo, off_hi, split_col =
        _tile_row_offsets(col_block_idx, layout.num_blocks, block_size)
    pattern_idx = rotation_idx + 1
    single_pattern = _num_sign_hypotheses(layout) == 1
    first_pattern = true
    for edge in 0:layout.num_edges-1
        alignment = _edge_alignment(layout, edge)
        if _direct_hypotheses(alignment)
            # One FFT per hypothesis.
            for combo in alignment.combos
                _fill_hypothesis_signs!(sign_lo, patterns, pattern_idx, layout, alignment,
                    combo, off_lo)
                _fill_hypothesis_signs!(sign_hi, patterns, pattern_idx, layout, alignment,
                    combo, off_hi)
                _modulate_tile!(modulated_tile, tile_t, sign_lo, sign_hi, split_col)
                mul!(modulated_tile, scratch.doppler_fft_plan, modulated_tile)
                single_pattern && return modulated_tile
                _max_power!(power, modulated_tile, first_pattern)
                first_pattern = false
            end
        else
            # One FFT per segment, then the combinations by Gray code.
            num_segments = alignment.num_segments
            segments = scratch.segment_tiles
            for seg in 0:num_segments-1
                _fill_segment_signs!(sign_lo, patterns, pattern_idx, layout, alignment,
                    seg, off_lo)
                _fill_segment_signs!(sign_hi, patterns, pattern_idx, layout, alignment,
                    seg, off_hi)
                zs = segments[seg + 1]
                _modulate_tile!(zs, tile_t, sign_lo, sign_hi, split_col)
                mul!(zs, scratch.doppler_fft_plan, zs)
            end
            # Combination 0: every segment +1.
            copyto!(modulated_tile, segments[1])
            for seg in 2:num_segments-1
                modulated_tile .+= segments[seg]
            end
            _add_max_power!(power, modulated_tile, segments[num_segments], 1f0, first_pattern)
            first_pattern = false
            # Gray code: step g flips segment trailing_zeros(g) + 1 (segment 0
            # keeps +1), so modulated_tile moves by ∓2 × that segment's transform.
            seg_signs = scratch.segment_signs
            fill!(seg_signs, 1f0)
            for g in 1:length(alignment.combos)-1
                seg = trailing_zeros(g) + 2
                seg_signs[seg] = -seg_signs[seg]
                _add_max_power!(power, modulated_tile, segments[seg], 2f0 * seg_signs[seg], false)
            end
        end
    end
    return power
end

# z[c, m] = tile_t[c, m] · sign[m], with `sign_lo` for the code-phase columns
# `1:split` and `sign_hi` for the rest (see `_tile_row_offsets`).
@inline function _modulate_tile!(z::Matrix{ComplexF32}, tile_t::Matrix{ComplexF32},
        sign_lo::AbstractVector{Float32}, sign_hi::AbstractVector{Float32}, split::Int)
    block_size, num_doppler_bins = size(tile_t)
    @inbounds for m in 1:num_doppler_bins
        s_lo = sign_lo[m]
        s_hi = sign_hi[m]
        @simd for c in 1:split
            z[c, m] = tile_t[c, m] * s_lo
        end
        @simd for c in split+1:block_size
            z[c, m] = tile_t[c, m] * s_hi
        end
    end
    return z
end

# z += step · zs, then power = |z|² (first) or max(power, |z|²), in one pass.
@inline function _add_max_power!(power::Matrix{Float32}, z::Matrix{ComplexF32},
        zs::Matrix{ComplexF32}, step::Float32, first::Bool)
    if first
        @inbounds @simd for i in eachindex(power, z, zs)
            v = muladd(step, zs[i], z[i])
            z[i] = v
            power[i] = abs2(v)
        end
    else
        @inbounds @simd for i in eachindex(power, z, zs)
            v = muladd(step, zs[i], z[i])
            z[i] = v
            power[i] = max(power[i], abs2(v))
        end
    end
    return power
end

# power = |z|² (first hypothesis) or max(power, |z|²).
@inline function _max_power!(power::Matrix{Float32}, z::Matrix{ComplexF32}, first::Bool)
    if first
        @inbounds @simd for i in eachindex(power, z)
            power[i] = abs2(z[i])
        end
    else
        @inbounds @simd for i in eachindex(power, z)
            power[i] = max(power[i], abs2(z[i]))
        end
    end
    return power
end

# Per-column block alignment (see `_sign_search_step_with_rotations!`) of tile
# `col_block_idx`: `off_lo` for local columns `1:split`, `off_hi` after. Within a tile
# `W(c)` grows by one per column from a multiple of `block_size`, so the rounded
# shift steps up exactly once.
@inline function _tile_row_offsets(col_block_idx::Int, num_blocks::Int, block_size::Int)
    off_lo = (num_blocks - col_block_idx) % num_blocks
    off_hi = (off_lo + 1) % num_blocks
    split = block_size - (block_size >> 1)
    return off_lo, off_hi, split
end

# Sign of pattern `q` at coherent-integration row `m` for a column whose
# sub-block partition starts at row `row_offset` (0-based): the row falls into
# coherent period `((m - 1 - row_offset) mod N) ÷ num_blocks`.
@inline function _fill_rotation_signs!(
    signs::AbstractVector{Float32},
    patterns::Matrix{Float32},
    q::Int,
    row_offset::Int,
    num_blocks::Int,
)
    num_doppler_bins = length(signs)
    @inbounds for m in 0:num_doppler_bins-1
        n = m - row_offset
        n < 0 && (n += num_doppler_bins)
        signs[m + 1] = patterns[n ÷ num_blocks + 1, q]
    end
    return signs
end

"""
    _sign_search_reference_step!(buf, cim, plan, patterns, col_fft_plan)

Test reference of [`_sign_search_tile_power!`](@ref), written independently of its
helpers: over a fully materialised coherent integration matrix, for every column `c`,
rotation `r`, bit-edge alignment `e` and bit sign combination, it FFTs the column times

    s[m] = patterns[mod(k(m), N_coh) + 1, r + 1] · d(k(m)),   k(m) = fld(m - off, num_blocks)

where `off` is the column's code-period boundary row (the per-column snap of
[`_sign_search_step_with_rotations!`](@ref)), so `k(m)` is row `m`'s code
period (`-1` for the leading rows), and `d(k)` is the sign of the bit code
period `k` falls in: bit edges at `first + j·bit_period`, `first = e ·
bit_period ÷ N_be`; code periods before the first edge (including `k = -1`)
form segment 0, whose sign is +1. Every sign combination of the other segments
is searched, except that a one-bit window at `e > 0` only searches the
transition. The max of `|·|²` goes into rotation `r`'s `samples_per_code`-wide
slice of `buf`, in sorted-Doppler row order.
"""
function _sign_search_reference_step!(
    buf::Matrix{Float32},
    cim::Matrix{ComplexF32},
    plan::AcquisitionPlan,
    patterns::Matrix{Float32},
    col_fft_plan,
)
    num_doppler_bins, samples_per_code = size(cim)
    num_blocks = plan.num_blocks
    block_size = plan.block_size
    num_coh = plan.num_coherently_integrated_code_periods
    num_bits = plan.num_bits
    bit_period = num_coh ÷ num_bits
    col = zeros(ComplexF32, num_doppler_bins)
    for c in 1:samples_per_code
        pc = c - 1
        wrap_sample = ((num_blocks - div(pc, block_size)) % num_blocks) * block_size + (pc % block_size)
        off = div(wrap_sample + (block_size >> 1), block_size) % num_blocks
        for r in 0:plan.num_secondary_rotations-1
            dst = view(buf, :, r * samples_per_code + c)
            fill!(dst, 0f0)
            for e in 0:plan.bit_edge_search_steps-1
                first = e * bit_period ÷ plan.bit_edge_search_steps
                edges = first == 0 ? [j * bit_period for j in 1:num_bits-1] :
                                     [first + j * bit_period for j in 0:num_bits-1]
                num_free = length(edges)            # segments after segment 0
                combos = num_bits == 1 && num_free == 1 ? [1] : collect(0:2^num_free-1)
                for combo in combos
                    for m in 0:num_doppler_bins-1
                        k = fld(m - off, num_blocks)
                        seg = count(<=(k), edges)
                        d = seg == 0 || iszero(combo & (1 << (seg - 1))) ? 1f0 : -1f0
                        col[m + 1] = cim[m + 1, c] * patterns[mod(k, num_coh) + 1, r + 1] * d
                    end
                    mul!(col, col_fft_plan, col)
                    for ω in 1:num_doppler_bins
                        row = plan.fftshift_perm[ω]
                        dst[row] = max(dst[row], abs2(col[ω]))
                    end
                end
            end
        end
    end
    return buf
end

"""
    _accumulate_prn_step_tiled!(nim, signal_block_ffts, plan, scratch, prn, accumulation_step_index, pass_idx)

One PRN × one non-coherent step × one Doppler pass (its own rows of `nim`) of the
N_nc > 1 pipeline: for each FM-DBZP column block, build the coherent tile from the
step's `signal_block_ffts` and accumulate its power into `nim`, through
[`_sign_search_tile_power!`](@ref) (one slice per rotation) off the simple path. Code
drift is folded into the destination columns.
"""
function _accumulate_prn_step_tiled!(
    nim::Matrix{Float32},
    signal_block_ffts::AbstractMatrix{ComplexF32},  # this step's (double_block_size, num_coh*num_blocks) slice
    plan::AcquisitionPlan,
    scratch,
    prn::Int,
    accumulation_step_index::Int,
    pass_idx::Int,
)
    num_doppler_bins = plan.pass_fft_bins
    simple_path = _simple_path_active(plan)
    rows = _pass_rows(plan, pass_idx)
    has_drift = _fill_code_drift_shifts!(scratch.code_drift_shifts, plan,
        accumulation_step_index, rows)
    block_idx_offset = (pass_idx - 1) * plan.num_blocks
    prn_conj_fft = plan.prn_conj_ffts[prn]
    patterns = simple_path ? _EMPTY_SIGN_PATTERNS : plan.sign_patterns_by_prn[prn]

    for col_block_idx in 0:plan.num_blocks-1
        tile_t = _build_search_tile_t!(scratch, signal_block_ffts, prn_conj_fft,
            col_block_idx, plan, simple_path)
        for slice_idx in 0:_num_search_slices(plan)-1
            power = _slice_power_tile!(scratch, tile_t, patterns, slice_idx,
                col_block_idx, plan, simple_path)
            _accumulate_power_tile_t!(nim, power, plan.samples_per_code,
                num_doppler_bins, scratch.code_drift_shifts, has_drift,
                col_block_idx * plan.block_size, rows,
                slice_idx * plan.samples_per_code)
        end
        _maybe_yield_block(plan, block_idx_offset + col_block_idx)
    end
    return nim
end

"""
    _accumulate_noncoherent_integration_step!(noncoherent_integration_matrix, coherent_integration_matrix, plan, scratch, prn, m)

Test counterpart of [`_accumulate_prn_step_tiled!`](@ref) for non-coherent step `m`
(0-based), over a fully materialised coherent integration matrix: column FFT, sign
search, code drift, accumulate into `noncoherent_integration_matrix`. Allocates its
sign-search buffers. The simple path uses the per-column fused kernels, since the plan's
batched FFT plan is tile-shaped. Single-grid plans only.
"""
function _accumulate_noncoherent_integration_step!(
    noncoherent_integration_matrix::Matrix{Float32},
    coherent_integration_matrix::Matrix{ComplexF32},
    plan::AcquisitionPlan,
    scratch,
    prn::Int,
    accumulation_step_index::Int,
)
    num_doppler_bins = plan.pass_fft_bins
    length(plan.doppler_bins) == num_doppler_bins || throw(ArgumentError(
        "_accumulate_noncoherent_integration_step! needs a single-grid plan " *
        "(max_doppler_passes = 1), got $(plan.num_doppler_passes) Doppler passes"))

    if _simple_path_active(plan)
        drift_shifts = length(scratch.code_drift_shifts) == num_doppler_bins ?
            scratch.code_drift_shifts : zeros(Int, num_doppler_bins)
        has_drift = _fill_code_drift_shifts!(drift_shifts, plan, accumulation_step_index,
            PassRows(num_doppler_bins))
        if !has_drift
            _accumulate_fftshifted_power_pilot!(
                noncoherent_integration_matrix, coherent_integration_matrix,
                scratch.col_buf, scratch.col_fft_plan,
                plan.samples_per_code, num_doppler_bins)
        else
            _accumulate_fftshifted_power_drift_pilot!(
                noncoherent_integration_matrix, coherent_integration_matrix,
                scratch.col_buf, scratch.col_fft_plan,
                plan.samples_per_code, num_doppler_bins,
                plan.fftshift_perm, drift_shifts)
        end
    else
        noncoherent_integration_buf =
            zeros(Float32, num_doppler_bins, size(noncoherent_integration_matrix, 2))
        _sign_search_reference_step!(noncoherent_integration_buf, coherent_integration_matrix,
            plan, plan.sign_patterns_by_prn[prn], scratch.col_fft_plan)
        _apply_code_drift!(noncoherent_integration_buf, plan, accumulation_step_index)
        noncoherent_integration_matrix .+= noncoherent_integration_buf
    end
end
# Uses thread 1's scratch (`_default_scratch`) and the plan's first PRN.
_accumulate_noncoherent_integration_step!(nim, cim, plan::AcquisitionPlan, accumulation_step_index::Int) =
    _accumulate_noncoherent_integration_step!(nim, cim, plan, _default_scratch(plan),
        first(plan.prns), accumulation_step_index)

# Transposed-tile counterpart of the `_accumulate_fftshifted_power*_pilot!` kernels:
# accumulate the power of a raw-order Doppler-domain `(block_size, num_doppler_bins)`
# tile (complex, or already power from `_sign_search_tile_power!`), folding the
# fftshift and, when `has_drift`, the code-drift shift. `slice_offset` selects the
# rotation's `samples_per_code`-wide slice, inside which the drift wraps. Only the
# pass's kept `rows` (`PassRows`) are accumulated; `code_drift_shifts[i]` is for the
# `i`-th. Iterating sorted rows makes each row's drift one offset over a contiguous run.
function _accumulate_power_tile_t!(
    accumulator::Matrix{Float32},
    tile_t::AbstractMatrix{<:Union{ComplexF32,Float32}},
    samples_per_code::Int,
    num_doppler_bins::Int,
    code_drift_shifts::Vector{Int},
    has_drift::Bool,
    dest_col_offset::Int,
    rows::PassRows,
    slice_offset::Int = 0,
)
    block_size = size(tile_t, 1)
    shift = num_doppler_bins ÷ 2
    front = num_doppler_bins - shift
    @inbounds for i in 1:rows.num_rows
        r = _raw_doppler_bin(rows.src_offset + i, shift, front)
        dst = rows.dest_offset + i
        if has_drift
            base = dest_col_offset + code_drift_shifts[i]
            for c in 1:block_size
                s = base + c - 1
                dst_col = slice_offset + (s >= samples_per_code ? s - samples_per_code : s) + 1
                accumulator[dst, dst_col] += _cell_power(tile_t[c, r])
            end
        else
            col0 = slice_offset + dest_col_offset
            @simd for c in 1:block_size
                accumulator[dst, col0 + c] += _cell_power(tile_t[c, r])
            end
        end
    end
    return accumulator
end

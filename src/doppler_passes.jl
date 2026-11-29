# Doppler search layout: FM-DBZP blocks per code period, and one wide grid or
# several narrow passes (#101).
#
# One pass with `num_blocks` blocks per code period covers `num_blocks × bin_width`
# of Doppler (`bin_width = fs / samples_per_code`), and `num_blocks` must divide
# `samples_per_code`. With sparse divisors (1.542 MHz → 1542 = 2·3·257) ±7 kHz forces
# 257 blocks, i.e. 257 Doppler bins with 6-sample blocks.
#
# Instead, a small divisor `B` covers the range in `P` passes. Pass `k` downconverts
# with `intermediate_frequency + f_k`, runs the unchanged FM-DBZP pipeline with `B`
# blocks and keeps the `K` bins nearest its centre; the kept bins tile one uniform
# grid of `P × K` bins:
#
#     global bin j  (frequency j·spacing, j = -(n÷2) .. n-1-n÷2, n = P·K)
#     pass k keeps j ∈ j0 + k·K .. j0 + k·K + K-1                 (j0 = -(n÷2))
#     pass k is centred on bin c_k = j0 + k·K + K÷2, i.e. f_k = c_k · spacing
#
# so its kept bins sit at local offsets -(K÷2) .. K-1-K÷2 of its fftshifted
# `M = N_coh · B`-bin grid. `P = 1`, `K = M` is the classic single-grid search.
#
# Why K < M: FM-DBZP correlates per block, so a Doppler `f` off the pass centre loses
# `|sinc(f · T_block)|²` (`T_block = 1 / (B · bin_width)`; within 0.05 dB of measured
# on GPS L1 C/A), -3.9 dB at a pass edge for every `B`. A single grid with the ideal
# divisor `B_min` loses `sinc²(f_max / (B_min·bin_width))` at the coverage edge
# (-2.9 dB for ±7 kHz at 1 ms, `B_min = 16`). Passes keep only bins whose whole width
# stays within that loss, so no searched Doppler does worse than on a well-chosen rate.

struct DopplerLayout
    num_blocks::Int       # FM-DBZP blocks per code period (divides samples_per_code)
    num_passes::Int       # P — narrow passes covering the Doppler range
    bins_per_pass::Int    # K — Doppler bins each pass contributes to the grid
end

# Bins of the stitched Doppler grid: `P · K`.
_grid_bins(layout::DopplerLayout) = layout.num_passes * layout.bins_per_pass

# Smallest divisor of `samples_per_code` >= `min_num_blocks`, or `nothing`.
function _smallest_valid_num_blocks(samples_per_code::Integer, min_num_blocks::Integer)
    for d in max(1, min_num_blocks):samples_per_code
        samples_per_code % d == 0 && return Int(d)
    end
    nothing
end

# Fewest blocks for a single grid's half-open Doppler range to reach
# ±min_doppler_coverage.
_min_num_blocks(min_doppler_coverage_hz, bin_width_hz, num_coherently_integrated_code_periods) =
    ceil(Int, 2 * min_doppler_coverage_hz / bin_width_hz +
              2 / num_coherently_integrated_code_periods)

"""
    _search_cost(samples_per_code, num_blocks, num_coherently_integrated_code_periods, num_passes, num_prns) -> Float64

Relative per-PRN cost of one coherent FM-DBZP search over `num_prns` PRNs,
used to choose between Doppler layouts.

Per pass, the pipeline runs `N_coh·B²` inner IFFTs of the padded length
`F = _inner_fft_size(2·samples_per_code/B)` and `B` Doppler FFTs of length
`M = N_coh·B` over `block_size` code phases each:

```
inner   = N_coh·B² × (_INNER_FFT_CALL_COST + F·log₂F)
doppler = samples_per_code·M·log₂M × w(M)
prep    = N_coh·B × (_INNER_FFT_CALL_COST + F·log₂F) + _DOWNCONVERT_COST × N_coh·samples_per_code
cost    = P × (inner + doppler + prep / cld(num_prns, workers))
w(M)    = _SMOOTH_DOPPLER_FFT_WEIGHT if M is 7-smooth, else _ROUGH_DOPPLER_FFT_WEIGHT
```

`workers` is the number of PRNs processed concurrently. `prep` (downconversion and the
`N_coh·B` forward double-block FFTs) is serial and shared, so it is amortized over the
PRNs per worker; it dominates for many passes over a long window at few PRNs. The
per-call constant is the fixed overhead of a small inner transform, which dominates for
short blocks. With code-Doppler compensation, `prep` adds
`_CODE_DOPPLER_COST * N_coh * B * F` of phase-ramp work.

The constants are a weighted least-squares fit to single-threaded 32-PRN `acquire!`
timings over 117 layouts (GPS L1 C/A, 1.024–16.368 MHz, `N_coh ∈ {1, 10}`, FFTL, AMD
Zen 5): median error 7%, and the model's cheapest layout is within 12% of the measured
fastest everywhere. Only the ranking matters.
"""
function _search_cost(samples_per_code::Integer, num_blocks::Integer,
                      num_coherently_integrated_code_periods::Integer, num_passes::Integer,
                      num_prns::Integer, compensate_code_doppler::Bool = false)
    B = num_blocks
    block_size = samples_per_code ÷ B
    F = _inner_fft_size(2 * block_size)
    M = num_coherently_integrated_code_periods * B
    inner_fft = _INNER_FFT_CALL_COST + F * log2(F)
    inner = num_coherently_integrated_code_periods * B^2 * inner_fft
    doppler_fft = M <= 1 ? 0.0 :
        float(samples_per_code) * M * log2(M) *
        (_largest_prime_factor(M) > 7 ? _ROUGH_DOPPLER_FFT_WEIGHT : _SMOOTH_DOPPLER_FFT_WEIGHT)
    prep = num_coherently_integrated_code_periods * B * inner_fft +
           _DOWNCONVERT_COST * num_coherently_integrated_code_periods * samples_per_code
    # Fractional-delay phase ramps touch every padded signal FFT once, shared by PRNs.
    if compensate_code_doppler && num_passes > 1
        prep += _CODE_DOPPLER_COST * num_coherently_integrated_code_periods * B * F
    end
    prns_per_worker = cld(max(1, num_prns), _num_prn_workers(num_prns))
    return num_passes * (inner + doppler_fft + prep / prns_per_worker)
end

# Use the same concurrency bound for planning and the scratch/task pool.
_num_prn_workers(num_prns::Integer) =
    min(Threads.nthreads(), max(1, Int(num_cores())), max(1, num_prns))

const _INNER_FFT_CALL_COST = 561.0
const _SMOOTH_DOPPLER_FFT_WEIGHT = 0.75
const _ROUGH_DOPPLER_FFT_WEIGHT = 1.18
const _DOWNCONVERT_COST = 23.0
# Estimated cost of a cached phase-factor load and complex multiply per FFT element.
const _CODE_DOPPLER_COST = 6.0

# Cost fraction of the single grid below which a multi-pass layout replaces it. A
# single grid with spare blocks loses less at its edges than passes do, so a gain
# within the model's error is not worth taking.
const _MULTI_PASS_MIN_GAIN = 0.9

# Without code-Doppler compensation, passes are considered only when the single grid
# needs at least this many times the blocks the coverage asks for (1.542 MHz: 257 for
# 16; 1.023 and 3.069 MHz: 31 for 16). Closer divisors (2.048 MHz at ±10 kHz: 32 for
# 22; 4 MHz at ±25 kHz: 80 for 52; 5 MHz at ±5 kHz, 5 ms: 20 for 11; 1.5 MHz: 20 for
# 16) keep the single grid and the lower loss its spare blocks give near 0 Hz.
const _SPARSE_DIVISOR_MIN_EXCESS = 1.9

# Maximum uncompensated code drift across a coherent window, in chips; below it no
# compensation is applied, as for narrow L1 searches.
const _MAX_CODE_DOPPLER_DRIFT = 0.1

_code_doppler_compensation(coverage, ratio, N_coh, bin_width) =
    coverage * ratio * N_coh / bin_width > _MAX_CODE_DOPPLER_DRIFT

"""
    _doppler_search_layout(samples_per_code, bin_width_hz, min_doppler_coverage_hz,
                           num_coherently_integrated_code_periods, max_doppler_passes,
                           num_prns) -> Union{DopplerLayout,Nothing}

Choose `num_blocks` and the pass layout for a search reaching
`±min_doppler_coverage_hz`. The default is one pass with the smallest divisor of
`samples_per_code` that reaches the coverage. When that divisor is sparse (see
`_SPARSE_DIVISOR_MIN_EXCESS`) and passes are allowed, every smaller divisor is tried as
a multi-pass layout holding the sensitivity bound at the top of this file; it wins if
it costs at most `_MULTI_PASS_MIN_GAIN` times the single grid by `_search_cost`.
Code drift above `_MAX_CODE_DOPPLER_DRIFT` (nonzero
`chip_rate_to_center_frequency_ratio`) also enables passes at ordinary rates, limits
their kept width, and picks the cheapest compensated layout outright.
`max_doppler_passes` caps the pass count (`nothing`: no cap); a cap that prevents
compensation keeps the single grid. Returns `nothing` if `samples_per_code` is smaller
than the blocks the coverage needs.
"""
function _doppler_search_layout(samples_per_code::Integer, bin_width_hz::Real,
                                min_doppler_coverage_hz::Real,
                                num_coherently_integrated_code_periods::Integer,
                                max_doppler_passes::Union{Integer,Nothing}, num_prns::Integer,
                                chip_rate_to_center_frequency_ratio::Real = 0.0,
                                candidates::Union{Nothing,Vector{DopplerLayout}} = nothing)
    N_coh = num_coherently_integrated_code_periods
    min_num_blocks = _min_num_blocks(min_doppler_coverage_hz, bin_width_hz, N_coh)
    single_num_blocks = _smallest_valid_num_blocks(samples_per_code, min_num_blocks)
    best = single_num_blocks === nothing ? nothing :
        DopplerLayout(single_num_blocks, 1, N_coh * single_num_blocks)
    pass_limit = something(max_doppler_passes, typemax(Int))
    compensate = _code_doppler_compensation(min_doppler_coverage_hz,
        chip_rate_to_center_frequency_ratio, N_coh, bin_width_hz)
    if candidates !== nothing && best !== nothing && (!compensate || pass_limit == 1)
        push!(candidates, best)
    end
    pass_limit > 1 || return best
    sparse_divisors = single_num_blocks === nothing ||
        single_num_blocks >= _SPARSE_DIVISOR_MIN_EXCESS * min_num_blocks
    (sparse_divisors || compensate) || return best
    # Code drift requires narrower passes: compare layouts at full cost, no speedup.
    fallback = best
    compensate && (best = nothing)
    best_cost = best === nothing ? Inf :
        _MULTI_PASS_MIN_GAIN * _search_cost(samples_per_code, single_num_blocks, N_coh, 1, num_prns)

    # Grid the passes must fill: the fewest bins (odd, so symmetric about 0)
    # that reach ±min_doppler_coverage. `spacing = bin_width / N_coh`.
    coverage_in_bins = min_doppler_coverage_hz * N_coh / bin_width_hz
    min_grid_bins = 2 * max(0, ceil(Int, coverage_in_bins - 1e-9)) + 1
    # Loss bound: a kept bin's far edge stays within `max_offset · B · bin_width` of
    # the pass centre, the coverage edge's offset on an ideal rate.
    max_offset = min_doppler_coverage_hz / (min_num_blocks * bin_width_hz)
    # Local bin edges must drift by at most the tolerance over N_coh periods.
    # spacing * T_coh = 1, so the limit in bins is tolerance / ratio.
    max_code_bins = compensate ?
        2 * floor(Int, _MAX_CODE_DOPPLER_DRIFT / chip_rate_to_center_frequency_ratio - 0.5) + 1 :
        typemax(Int)
    last_divisor = something(single_num_blocks, samples_per_code + 1) - 1
    compensate && (last_divisor = something(single_num_blocks, samples_per_code))
    for B in 1:last_divisor
        samples_per_code % B == 0 || continue
        M = N_coh * B
        # Kept offsets -(K÷2) .. K-1-K÷2: the farthest edge is (K÷2 + 1/2)
        # bins out, which must stay within max_offset · B · N_coh bins.
        half = floor(Int, max_offset * B * N_coh - 0.5 + 1e-9)
        half < 0 && continue
        max_bins_per_pass = min(M, 2 * half + 1, max_code_bins)
        max_bins_per_pass >= 1 || continue
        num_passes = cld(min_grid_bins, max_bins_per_pass)
        num_passes <= pass_limit || continue
        layout = DopplerLayout(B, num_passes, cld(min_grid_bins, num_passes))
        # The stitched grid must not span more than the sampling frequency, or
        # passes would search aliases of frequencies already on it.
        _grid_bins(layout) <= N_coh * samples_per_code || continue
        candidates !== nothing && push!(candidates, layout)
        cost = _search_cost(samples_per_code, B, N_coh, num_passes, num_prns, compensate)
        if cost < best_cost
            best_cost = cost
            best = layout
        end
    end
    # Honour the user's pass cap even if it cannot meet the drift tolerance.
    return best === nothing ? fallback : best
end

# Doppler grid of a layout, in Hz: `n = P·K` bins at multiples of `spacing` from
# `-(n÷2)·spacing`, the fftshifted FFT-bin order.
function _doppler_grid_hz(layout::DopplerLayout, bin_width_hz::Real,
                          num_coherently_integrated_code_periods::Integer)
    spacing = bin_width_hz / num_coherently_integrated_code_periods
    n = _grid_bins(layout)
    return range(-(n ÷ 2) * spacing, step = spacing, length = n)
end

# Centre frequency (Hz) of each pass: bin `c_k = -(n÷2) + k·K + K÷2`.
function _doppler_pass_offsets_hz(layout::DopplerLayout, bin_width_hz::Real,
                                  num_coherently_integrated_code_periods::Integer)
    spacing = bin_width_hz / num_coherently_integrated_code_periods
    P, K = layout.num_passes, layout.bins_per_pass
    n = _grid_bins(layout)
    return [(-(n ÷ 2) + k * K + K ÷ 2) * spacing for k in 0:P-1]
end

# The rows one Doppler pass contributes: sorted rows
# `src_offset+1 : src_offset+num_rows` of the pass's own FM-DBZP grid land on
# rows `dest_offset+1 : dest_offset+num_rows` of the stitched grid. A single
# untrimmed pass keeps every row in place (both offsets 0).
struct PassRows
    src_offset::Int
    num_rows::Int
    dest_offset::Int
end

PassRows(num_rows::Int) = PassRows(0, num_rows, 0)

@inline _pass_rows(plan::AcquisitionPlan, pass_idx::Int) =
    PassRows(plan.pass_row_offset, plan.doppler_bins_per_pass,
        (pass_idx - 1) * plan.doppler_bins_per_pass)

# Inverse of `_pass_rows`: stitched row → `(pass_idx, sorted row in that pass's grid)`.
@inline function _doppler_row_to_pass(plan::AcquisitionPlan, row::Int)
    K = plan.doppler_bins_per_pass
    pass_idx = (row - 1) ÷ K + 1
    return pass_idx, plan.pass_row_offset + (row - 1) % K + 1
end

# Rows on either side of `row` for subsample interpolation, or `0` where there is
# none. One whole untrimmed pass spans its alias period, so its ends wrap; a stitched
# or trimmed grid stops at the coverage edge.
@inline function _doppler_neighbour_rows(plan::AcquisitionPlan, row::Int)
    n = length(plan.doppler_bins)
    wraps = plan.num_doppler_passes == 1 && plan.doppler_bins_per_pass == plan.pass_fft_bins
    left = row > 1 ? row - 1 : (wraps ? n : 0)
    right = row < n ? row + 1 : (wraps ? 1 : 0)
    return left, right
end

function _largest_prime_factor(n::Integer)
    n <= 1 && return 1
    largest = 1
    p = 2
    while p * p <= n
        while n % p == 0
            largest = p
            n ÷= p
        end
        p += 1
    end
    n > 1 ? Int(n) : largest
end

# Noise estimators for the FM-DBZP search grid
# (`power_bins`: (num_doppler_bins, num_code_phase_bins)).

"""
    AbstractNoiseEstimator

Selects the noise-power estimator of the CFAR test statistic. Fixed in the
[`AcquisitionPlan`](@ref) via the `noise_estimator` keyword of [`plan_acquire`](@ref):

```julia
plan = plan_acquire(signal, sampling_frequency, prns;
    noise_estimator = OppositeRowNoiseEstimator())  # default

plan = plan_acquire(signal, sampling_frequency, prns;
    noise_estimator = GlobalMeanNoiseEstimator())   # alternative
```

See [`OppositeRowNoiseEstimator`](@ref) and [`GlobalMeanNoiseEstimator`](@ref). Not
exported: write `Acquisition.AbstractNoiseEstimator` to subtype it.
"""
abstract type AbstractNoiseEstimator end

"""
    OppositeRowNoiseEstimator()

Default noise estimator: the mean of the Doppler row half the search grid
(`num_doppler_bins ÷ 2`) away from the peak, across all code phases.

## Why this is the default

On real IF signals the noise floor is not i.i.d. across Doppler: DC offset, IF spurs,
narrowband interferers and ADC nonlinearity inflate specific Doppler rows. A global mean
folds those hot rows into the noise estimate, so false alarms cluster at specific
Doppler offsets. A single row conditions the estimate on Doppler, and the opposite row
is far from any signal mainlobe and sidelobes. This mirrors GNSS-SDR's
`pcps_acquisition::max_to_input_power_statistic`. Its variance is somewhat larger than
the global mean's, but on Doppler-banded signals the false-alarm rate drops by an order
of magnitude or more.

Use [`GlobalMeanNoiseEstimator`](@ref) for synthetic AWGN signals, where the noise
really is flat across Doppler and its ~`num_doppler_bins`× more samples give a
lower-variance estimate.
"""
struct OppositeRowNoiseEstimator <: AbstractNoiseEstimator end

"""
    GlobalMeanNoiseEstimator()

Alternative noise estimator: the mean of every cell of the search grid outside
`±samples_per_chip` of the peak column. The lowest-variance estimator when the per-cell
noise is i.i.d., as in synthetic AWGN signals (e.g. from
[`generate_test_signal`](@ref)). Biased on real IF recordings, whose Doppler-dependent
noise floor causes false alarms; see [`OppositeRowNoiseEstimator`](@ref) (the default).
"""
struct GlobalMeanNoiseEstimator <: AbstractNoiseEstimator end

# ============================================================================
# Internal helpers
# ============================================================================

# Find the peak and fill per-column sums (for `GlobalMeanNoiseEstimator`) in one pass.
# Returns (peak_value, peak_doppler_bin, peak_code_phase_bin).
function _findmax_and_colsums!(col_sums::Vector{T}, power_bins::AbstractMatrix{T}) where {T<:AbstractFloat}
    num_doppler_bins, num_code_phase_bins = size(power_bins)
    peak_power          = power_bins[1, 1]
    peak_code_phase_bin = 1
    @inbounds for c in 1:num_code_phase_bins
        col_sum = zero(T)
        col_max = power_bins[1, c]
        @simd for r in 1:num_doppler_bins
            v = power_bins[r, c]
            col_sum += v
            col_max = max(col_max, v)
        end
        col_sums[c] = col_sum
        if col_max > peak_power
            peak_power          = col_max
            peak_code_phase_bin = c
        end
    end
    peak_doppler_bin = 1
    @inbounds for r in 1:num_doppler_bins
        if power_bins[r, peak_code_phase_bin] == peak_power
            peak_doppler_bin = r
            break
        end
    end
    peak_power, peak_doppler_bin, peak_code_phase_bin
end

# Mean over a single Doppler row, without exclusion.
function _row_mean(power_bins::AbstractMatrix{T}, row::Int) where {T<:AbstractFloat}
    num_code_phase_bins = size(power_bins, 2)
    s = zero(T)
    @inbounds @simd for c in 1:num_code_phase_bins
        s += power_bins[row, c]
    end
    s / T(num_code_phase_bins)
end

# Cell-averaging noise estimate from `col_sums`, excluding ±1 chip around the peak.
function _global_mean_from_colsums(
    col_sums::Vector{T},
    num_doppler_bins::Int,
    peak_code_phase_bin::Int,
    samples_per_chip::Int,
) where {T<:AbstractFloat}
    num_code_phase_bins = length(col_sums)
    excl_col_lo   = max(1, peak_code_phase_bin - samples_per_chip)
    excl_col_hi   = min(num_code_phase_bins, peak_code_phase_bin + samples_per_chip)
    num_excl_cols = excl_col_hi - excl_col_lo + 1
    total_power = zero(T)
    excl_power  = zero(T)
    @inbounds for c in 1:num_code_phase_bins
        col_sum = col_sums[c]
        total_power += col_sum
        if excl_col_lo <= c <= excl_col_hi
            excl_power += col_sum
        end
    end
    (total_power - excl_power) / T((num_code_phase_bins - num_excl_cols) * num_doppler_bins)
end

# ============================================================================
# Public API: est_signal_noise_power dispatched by estimator type
# ============================================================================

"""
    est_signal_noise_power(power_bins, sampling_frequency, chip_rate, col_sums,
                           estimator = OppositeRowNoiseEstimator())

Estimate `(signal_power, noise_power, peak_code_phase_bin, peak_doppler_bin)`
from a noncoherent-integration `power_bins` matrix using the given
[`AbstractNoiseEstimator`](@ref).

`power_bins` is `(num_doppler_bins, num_code_phase_bins)`. The peak is found over the
whole grid. See [`OppositeRowNoiseEstimator`](@ref) (default) and
[`GlobalMeanNoiseEstimator`](@ref) for the choice, normally made through the
`noise_estimator` keyword of [`plan_acquire`](@ref); this lower-level function serves
tests and custom pipelines.

## Arguments

- `col_sums`: length-`samples_per_code` scratch vector. Always written,
  only read by `GlobalMeanNoiseEstimator`.
"""
function est_signal_noise_power(
    power_bins::AbstractMatrix{T},
    sampling_frequency,
    chip_rate,
    col_sums::Vector{T},
    ::OppositeRowNoiseEstimator = OppositeRowNoiseEstimator(),
) where {T<:AbstractFloat}
    num_doppler_bins = size(power_bins, 1)
    peak_power, peak_doppler_bin, peak_code_phase_bin =
        _findmax_and_colsums!(col_sums, power_bins)
    # Opposite Doppler row, half the grid away.
    opp_row = mod(peak_doppler_bin - 1 + num_doppler_bins ÷ 2, num_doppler_bins) + 1
    noise_power = _row_mean(power_bins, opp_row)
    signal_power = peak_power - noise_power
    signal_power, noise_power, peak_code_phase_bin, peak_doppler_bin
end

function est_signal_noise_power(
    power_bins::AbstractMatrix{T},
    sampling_frequency,
    chip_rate,
    col_sums::Vector{T},
    ::GlobalMeanNoiseEstimator,
) where {T<:AbstractFloat}
    samples_per_chip = floor(Int, sampling_frequency / chip_rate)
    num_doppler_bins = size(power_bins, 1)
    peak_power, peak_doppler_bin, peak_code_phase_bin =
        _findmax_and_colsums!(col_sums, power_bins)
    noise_power = _global_mean_from_colsums(col_sums, num_doppler_bins, peak_code_phase_bin, samples_per_chip)
    signal_power = peak_power - noise_power
    signal_power, noise_power, peak_code_phase_bin, peak_doppler_bin
end

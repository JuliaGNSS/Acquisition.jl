"""
    cfar_threshold(pfa, num_cells; num_noncoherent_integrations=1)

Compute the CFAR (Constant False Alarm Rate) detection threshold for a given
probability of false alarm.

The threshold is set so that the probability of any noise-only cell among the
`num_cells` search cells exceeding it equals `pfa`.

The test statistic is `peak_power / noise_power` (the [`peak_to_noise_ratio`](@ref
AcquisitionResults) field of [`AcquisitionResults`](@ref)).

# Arguments

  - `pfa`: Target probability of false alarm (e.g., `0.01`). Must be in `(0, 1)`.
  - `num_cells`: Total number of search cells (typically `num_code_phases * num_doppler_bins`).

# Keyword Arguments

  - `num_noncoherent_integrations`: Number of non-coherent integration dwells (default: `1`).

# Returns

Threshold value to compare against `result.peak_to_noise_ratio`.

# Example

```julia
using Acquisition, GNSSSignals

signal = GPSL1CA()
(; samples, sampling_frequency, intermediate_frequency) = Acquisition.generate_test_signal(signal, 1)
results = acquire(signal, samples, sampling_frequency, 1:32; intermediate_frequency)
detected = filter(is_detected, results)
```

# Mathematical Background

Under H0 (noise only), each power bin `|I|² + |Q|²` is χ²(2) with mean 2 (Springer
Handbook of GNSS, Eq. 14.26). After `M` non-coherent integrations the raw power
`S_nc ~ χ²(2M)` (Eq. 14.28), and with `noise_power ≈ 2M` the statistic
`peak_to_noise_ratio = S_nc / noise_power ~ Gamma(M, 1/M)`.

The threshold is its quantile at `1 - pfa_per_cell`, with the Bonferroni-like
`pfa_per_cell = 1 - (1 - pfa)^(1/num_cells)`.

# References

  - Springer Handbook of GNSS, Section 14.3.1 "Test Statistics", Eq. 14.28–14.30
  - GNSS-SDR PCPS Acquisition: `pcps_acquisition::calculate_threshold()`
  - Kay Borre et al., "A Software-Defined GPS and Galileo Receiver", Birkhäuser, 2007

# See also

[`AcquisitionResults`](@ref), [`acquire`](@ref)
"""
function cfar_threshold(pfa, num_cells; num_noncoherent_integrations = 1)
    num_noncoherent_integrations > 0 ||
        throw(ArgumentError("num_noncoherent_integrations must be positive"))
    pfa_per_cell = _pfa_per_cell(pfa, num_cells)
    # M * peak_to_noise_ratio ~ Gamma(M, 1) (see docstring); invert its upper tail at
    # q = pfa_per_cell.
    a = Float64(num_noncoherent_integrations)
    p_lower = 1.0 - pfa_per_cell
    q_upper = pfa_per_cell
    x = gamma_inc_inv(a, p_lower, q_upper)
    # Back to the peak_to_noise_ratio scale.
    Float64(x / a)
end

"""
    cfar_threshold(result::AcquisitionResults; pfa = 0.01)

CFAR threshold on `result.peak_to_noise_ratio` at false-alarm probability `pfa` for
the search that produced `result`. Without a sign search this is
`cfar_threshold(pfa, get_num_cells(result); num_noncoherent_integrations)`.

After a sign search (bit polarities with `num_coherently_integrated_code_periods`
longer than a bit, or `bit_edge_search_steps > 1`), each cell is the maximum over
several correlated hypotheses. That raises the noise floor and shortens the tail, so the
χ² threshold would be far too high and cost sensitivity. The threshold then comes from
the null distribution of that maximum ([`SignSearchNull`](@ref Acquisition.SignSearchNull)),
computed by [`plan_acquire`](@ref), with the same correction across
`get_num_cells(result)` cells.
"""
function cfar_threshold(result::AcquisitionResults; pfa = 0.01)
    return _cfar_threshold(pfa, get_num_cells(result),
        result.num_noncoherent_integrations, result.sign_search_null)
end

_cfar_threshold(pfa, num_cells, num_noncoherent_integrations, ::Nothing) =
    cfar_threshold(pfa, num_cells; num_noncoherent_integrations)

_cfar_threshold(pfa, num_cells, num_noncoherent_integrations, null::SignSearchNull) =
    _threshold(null, _pfa_per_cell(pfa, num_cells))

# `1 - (1 - pfa)^(1/num_cells)`, computed accurately for tiny per-cell probabilities.
function _pfa_per_cell(pfa, num_cells)
    0 < pfa < 1 || throw(ArgumentError("pfa must be in (0, 1), got $pfa"))
    num_cells > 0 || throw(ArgumentError("num_cells must be positive, got $num_cells"))
    return -expm1(log1p(-pfa) / num_cells)
end

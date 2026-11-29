# Number of bit polarity hypotheses: the first bit's sign is fixed, the
# other `num_bits - 1` bits each take ±1.
@inline _num_bit_combos(num_bits::Int) = 1 << (num_bits - 1)

"""
    sign_patterns(secondary_code, prn, num_bits, num_secondary_rotations, num_coh_periods, use_secondary_code)
        -> Matrix{Float32}  # (num_coh_periods, num_patterns)

Enumerate ±1 sign patterns over `num_coh_periods` coherent code periods, one per column,
as the Cartesian product (rotation-major, bit-minor) of
- bit polarities: `2^(num_bits − 1)` patterns with `d[0] = +1` fixed;
- secondary-code rotations: rotation `r ∈ 0..L−1` has signs
  `get_secondary_code_chip(sec, prn, (k + r) mod L)` for `k = 0..N−1`. A single all-`+1`
  pattern when `use_secondary_code = false` or `num_secondary_rotations == 1`.

Production uses only the rotation axis (`num_bits = 1`) and adds bit signs per bit-edge
alignment itself ([`_fill_hypothesis_signs!`](@ref)); the bit axis serves the reference
[`_sign_search_step_with_rotations!`](@ref).
"""
function sign_patterns(secondary_code, prn::Int, num_bits::Int,
                       num_secondary_rotations::Int, num_coh_periods::Int,
                       use_secondary_code::Bool)
    num_bit_combos = _num_bit_combos(num_bits)
    sec_active = use_secondary_code && num_secondary_rotations > 1
    num_sec = sec_active ? num_secondary_rotations : 1
    coh_per_bit = num_coh_periods ÷ num_bits
    L = sec_active ? num_secondary_rotations : 1
    patterns = Matrix{Float32}(undef, num_coh_periods, num_bit_combos * num_sec)
    col = 0
    for r in 0:num_sec-1
        for d in 0:num_bit_combos-1
            col += 1
            for k in 0:num_coh_periods-1
                bit_idx = k ÷ coh_per_bit
                data_sign = bit_idx == 0 ? 1.0f0 :
                    (((d >> (bit_idx - 1)) & 1) == 0 ? 1.0f0 : -1.0f0)
                sec_sign = sec_active ?
                    Float32(get_secondary_code_chip(secondary_code, prn, mod(k + r, L))) : 1.0f0
                @inbounds patterns[k + 1, col] = data_sign * sec_sign
            end
        end
    end
    return patterns
end

"""
    combined_phase_patterns(patterns, num_coh_periods)
        -> Array{ComplexF32, 3}  # (num_coh_periods, num_patterns, num_coh_periods)

Pre-multiply each ±1 sign pattern by the inter-sub-block DFT phase ramp so the
reference kernel's ([`_rotation_column!`](@ref)) combination across sub-blocks becomes a
full length-`num_doppler_bins` column FFT (LongL5I-equivalent). Test-only: production
computes that FFT directly ([`_sign_search_tile_power!`](@ref)). Without the ramp,
`Σ_p sign[p] · sub_block_FFT_p[ω]` is matched-filter optimal only on the coarse 1-kHz
sub-block grid; between grid points the inter-sub-block phase rotates by a δ per code
period that ±1 cannot fit, losing ≈3–8 dB.

A length-N column FFT decomposes exactly as

    FFT_N(x)[ω] = Σ_p exp(-2πi · p · s / N_coh) · sub_block_FFT_p[ω],  s = ω mod N_coh

so the optimal NH10-rotation-aware combination at fine-bin class `s` is

    Σ_p NH10[(p+r) mod L] · exp(-2πi · p · s / N_coh) · sub_block_FFT_p[ω].

so `out[p+1, q, s+1] = patterns[p+1, q] · exp(-2πi · p · s / N_coh)` is computed once
per plan, for each of the `num_coh_periods` fine classes `s` (raw-order ω with equal
residue share a ramp).
"""
function combined_phase_patterns(patterns::Matrix{Float32}, num_coh_periods::Int)
    num_patterns = size(patterns, 2)
    size(patterns, 1) == num_coh_periods || throw(ArgumentError(
        "patterns has $(size(patterns, 1)) rows but num_coh_periods=$num_coh_periods"))
    out = Array{ComplexF32, 3}(undef, num_coh_periods, num_patterns, num_coh_periods)
    # Divide last, the op order the tests reproduce.
    @inbounds for s in 0:num_coh_periods-1, q in 1:num_patterns, p in 0:num_coh_periods-1
        phase = cispi(-2.0f0 * p * s / num_coh_periods)   # exp(-2πi · p · s / N_coh)
        out[p + 1, q, s + 1] = patterns[p + 1, q] * phase
    end
    return out
end

"""
    tile_phase_patterns(combined_phase_patterns, num_doppler_bins)
        -> Array{ComplexF32, 3}  # (num_doppler_bins, num_coh_periods, num_patterns)

Expand the compact phasor table of [`combined_phase_patterns`](@ref) into the `(ω, p, q)`
form the test-only reference kernel [`_rotation_column!`](@ref) consumes:
`num_doppler_bins / num_coh_periods` copies, fine class `s = (ω-1) mod num_coh_periods`.
Looking up the compact form per ω needs a modulo and a non-contiguous load, which
defeats SIMD; tiling costs `num_blocks×` storage (~120 kB per PRN at L5I/12 MHz).
"""
function tile_phase_patterns(combined::Array{ComplexF32, 3}, num_doppler_bins::Int)
    num_coh_periods = size(combined, 1)
    num_patterns    = size(combined, 2)
    size(combined, 3) == num_coh_periods || throw(ArgumentError(
        "combined has $(size(combined, 3)) fine-bin classes, expected num_coh_periods=$num_coh_periods"))
    num_doppler_bins % num_coh_periods == 0 || throw(ArgumentError(
        "num_doppler_bins=$num_doppler_bins must be a multiple of num_coh_periods=$num_coh_periods"))
    out = Array{ComplexF32, 3}(undef, num_doppler_bins, num_coh_periods, num_patterns)
    @inbounds for q in 1:num_patterns, p in 1:num_coh_periods
        for ω in 1:num_doppler_bins
            s = (ω - 1) % num_coh_periods
            out[ω, p, q] = combined[p, q, s + 1]
        end
    end
    return out
end

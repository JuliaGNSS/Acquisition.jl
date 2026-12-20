# test/noncoherent_integration.jl
#
# Kernel-level tests: they materialise one FM-DBZP grid and read it against
# `plan.doppler_bins`, so every plan here is pinned to a single Doppler grid
# (`max_doppler_passes = 1`). Doppler passes are covered in test/doppler_passes.jl.
# Tests for noncoherent integration: column FFT accumulation, bit search, code drift correction

@testset "Fused FFT+|x|²+code-drift+fftshift kernel matches unfused pipeline" begin
    # Issue #62: extends the slice-5 fusion to the multistep simple path by
    # folding `_apply_code_drift!` into the per-column accumulator loop. Raw FFT
    # bin r writes its (c) cell into nim[fftshift_perm[r], (c + shift) mod spc]
    # where `shift` is the drift of the DESTINATION sorted-Doppler row —
    # code_drift_shifts[fftshift_perm[r]], keyed on doppler_bins[fftshift_perm[r]]
    # (Issue #74; previously mis-keyed on the raw bin). The unfused reference
    # therefore fftshift-scatters into sorted-Doppler order FIRST, then drifts
    # each sorted row by its own shift — matching the sign-search path.
    Random.seed!(20260526)
    sampling_freq_hz_test = 5.0e6
    carrier_freq_hz_test = 1.57542e9  # GPS L1
    for (num_doppler_bins, samples_per_code, accumulation_step) in [
        (64, 256, 5),       # non-zero step
        (321, 128, 3),      # large num_doppler_bins
        (8, 5000, 7),       # L1CA 5MHz / N_coh=1 / N_nc=8 (the canonical issue-62 case)
        (32, 2048, 0),      # step 0: drift must be a no-op
    ]
        cim_template = randn(ComplexF32, num_doppler_bins, samples_per_code)
        col_proto = zeros(ComplexF32, num_doppler_bins)
        col_fft_plan = plan_fft!(col_proto)
        fftshift_perm = [mod(r - 1 + num_doppler_bins ÷ 2, num_doppler_bins) + 1
                         for r in 1:num_doppler_bins]

        # Synthetic doppler grid in sorted order (matches plan.doppler_bins).
        doppler_coverage_hz = 32_000.0
        doppler_bins = range(-doppler_coverage_hz / 2,
                              step = doppler_coverage_hz / num_doppler_bins,
                              length = num_doppler_bins)
        coherent_duration_s = samples_per_code / sampling_freq_hz_test
        # Raw shifts for the reference circshift (any integer is fine).
        raw_shifts = [round(Int, doppler_bins[r] * accumulation_step *
                       coherent_duration_s * sampling_freq_hz_test / carrier_freq_hz_test)
                      for r in 1:num_doppler_bins]
        # Fused kernels expect shifts normalised to [0, samples_per_code) so
        # they can replace `mod` with a single conditional subtract — matches
        # the convention `_fill_code_drift_shifts!` writes.
        norm_shifts = [mod(s, samples_per_code) for s in raw_shifts]

        # Reference: unfused pipeline (pilot accumulator → fftshift scatter into
        # sorted-Doppler order → row-wise circshift by each sorted row's drift).
        ref_acc = zeros(Float32, num_doppler_bins, samples_per_code)
        ref_buf = zeros(Float32, num_doppler_bins, samples_per_code)
        col_buf = zeros(ComplexF32, num_doppler_bins)
        Acquisition._accumulate_noncoherent_integration_pilot!(ref_buf, copy(cim_template),
            col_buf, col_fft_plan, samples_per_code)
        Acquisition._scatter_fftshift_accumulate!(ref_acc, ref_buf, fftshift_perm, samples_per_code)
        # Apply the row-wise circular shift in sorted-Doppler order (Issue #74):
        # sorted row `row` drifts by its own doppler_bins[row]-derived shift.
        if accumulation_step != 0
            row_buf = zeros(Float32, samples_per_code)
            row_shift_buf = zeros(Float32, samples_per_code)
            for row in 1:num_doppler_bins
                raw_shifts[row] == 0 && continue
                row_buf .= view(ref_acc, row, :)
                circshift!(row_shift_buf, row_buf, raw_shifts[row])
                ref_acc[row, :] .= row_shift_buf
            end
        end

        # Fused: per-column path
        fused_acc = zeros(Float32, num_doppler_bins, samples_per_code)
        Acquisition._accumulate_fftshifted_power_drift_pilot!(fused_acc, copy(cim_template),
            zeros(ComplexF32, num_doppler_bins), col_fft_plan,
            samples_per_code, num_doppler_bins, fftshift_perm, norm_shifts)
        @test fused_acc ≈ ref_acc

        # Fused: transposed-tile path (production simple path). The kernel
        # consumes an already Doppler-transformed (code phase, Doppler) tile.
        tile_t = permutedims(fft(cim_template, 1))
        fused_acc_t = zeros(Float32, num_doppler_bins, samples_per_code)
        Acquisition._accumulate_power_tile_t!(fused_acc_t, tile_t, samples_per_code,
            num_doppler_bins, norm_shifts, accumulation_step != 0, 0,
            Acquisition.PassRows(num_doppler_bins))
        @test fused_acc_t ≈ ref_acc
    end
end

@testset "Fused pilot drift kernel indexes shift by destination Doppler row (Issue #74)" begin
    # Issue #74: `code_drift_shifts` is indexed by SORTED-Doppler row (it is
    # filled from `plan.doppler_bins[r]`). The fused pilot kernels iterate raw
    # FFT bins `r`, write the cell to sorted row `fftshift_perm[r]`, and so must
    # shift by the drift of the DESTINATION row — `code_drift_shifts[perm[r]]`,
    # whose true Doppler is `doppler_bins[perm[r]]` — not `code_drift_shifts[r]`
    # (the row half the searched band away). This mirrors the sign-search path
    # (`_accumulate_sign_tile!`), which drifts in sorted-Doppler row order.
    #
    # Correct reference pipeline: pilot accumulator (raw order) → fftshift
    # scatter into sorted-Doppler order → row-wise circshift by each SORTED
    # row's own drift. Equivalent to the sign path's shift-then-scatter.
    Random.seed!(20260702)
    sampling_freq_hz_test = 5.0e6
    carrier_freq_hz_test = 1.57542e9  # GPS L1
    for (num_doppler_bins, samples_per_code, accumulation_step) in [
        (64, 5000, 60),     # T_coh≈1ms, large-N_nc → row-dependent drift
        (322, 5000, 120),   # large num_doppler_bins
        (8, 5000, 60),      # L1CA 5 MHz / N_coh=1 / large-N_nc weak-signal dwell
    ]
        cim_template = randn(ComplexF32, num_doppler_bins, samples_per_code)
        col_fft_plan = plan_fft!(zeros(ComplexF32, num_doppler_bins))
        fftshift_perm = [mod(r - 1 + num_doppler_bins ÷ 2, num_doppler_bins) + 1
                         for r in 1:num_doppler_bins]

        doppler_coverage_hz = 10_000.0
        doppler_bins = range(-doppler_coverage_hz / 2,
                              step = doppler_coverage_hz / num_doppler_bins,
                              length = num_doppler_bins)
        coherent_duration_s = samples_per_code / sampling_freq_hz_test
        # `code_drift_shifts[row]` is indexed by SORTED-Doppler row.
        raw_shifts = [round(Int, doppler_bins[row] * accumulation_step *
                       coherent_duration_s * sampling_freq_hz_test / carrier_freq_hz_test)
                      for row in 1:num_doppler_bins]
        norm_shifts = [mod(s, samples_per_code) for s in raw_shifts]
        # Guard the test's own premise: the drift must be non-zero and must
        # differ between a raw bin and its fftshift destination (otherwise the
        # wrong-vs-right indexing would be indistinguishable).
        @test any(!=(0), raw_shifts)
        @test any(r -> raw_shifts[r] != raw_shifts[fftshift_perm[r]], 1:num_doppler_bins)

        # Correct reference: scatter into sorted order FIRST, then drift each
        # sorted row by its own shift.
        ref_buf = zeros(Float32, num_doppler_bins, samples_per_code)
        Acquisition._accumulate_noncoherent_integration_pilot!(ref_buf, copy(cim_template),
            zeros(ComplexF32, num_doppler_bins), col_fft_plan, samples_per_code)
        ref_acc = zeros(Float32, num_doppler_bins, samples_per_code)
        Acquisition._scatter_fftshift_accumulate!(ref_acc, ref_buf, fftshift_perm, samples_per_code)
        row_buf = zeros(Float32, samples_per_code)
        row_shift_buf = zeros(Float32, samples_per_code)
        for row in 1:num_doppler_bins
            raw_shifts[row] == 0 && continue
            row_buf .= view(ref_acc, row, :)
            circshift!(row_shift_buf, row_buf, raw_shifts[row])
            ref_acc[row, :] .= row_shift_buf
        end

        fused_acc = zeros(Float32, num_doppler_bins, samples_per_code)
        Acquisition._accumulate_fftshifted_power_drift_pilot!(fused_acc, copy(cim_template),
            zeros(ComplexF32, num_doppler_bins), col_fft_plan,
            samples_per_code, num_doppler_bins, fftshift_perm, norm_shifts)
        @test fused_acc ≈ ref_acc

        tile_t = permutedims(fft(cim_template, 1))
        fused_acc_t = zeros(Float32, num_doppler_bins, samples_per_code)
        Acquisition._accumulate_power_tile_t!(fused_acc_t, tile_t, samples_per_code,
            num_doppler_bins, norm_shifts, true, 0, Acquisition.PassRows(num_doppler_bins))
        @test fused_acc_t ≈ ref_acc
    end
end

@testset "_fill_code_drift_shifts! has_drift flag and non-drift dispatch" begin
    # Validate the early-exit that lets the multistep simple path skip the
    # fused-drift kernel and run the SIMD-friendly slice-5 kernel when every
    # row's rounded drift is zero. Two scenarios:
    #   (a) L1CA / 5 MHz / N_coh=1: doppler×step×T_coh×fs/chip_rate rounds to 0 for
    #       every row up to N_nc≈8. has_drift must stay false → dispatcher
    #       must produce the same output as the non-drift kernel run direct.
    #   (b) L1CA / 2.048 MHz / N_coh=20: drift is large enough that some
    #       rows are non-zero at step=7. has_drift must flip to true and
    #       shifts must be normalised to [0, samples_per_code).
    Random.seed!(20260526)

    # (a) all-zero drift on the simple/batched path
    plan_a = plan_acquire(GPSL1CA(), 5.0e6Hz, [1];
        max_doppler_passes = 1, min_doppler_coverage = 2000Hz, num_noncoherent_integrations = 8)
    n_dop_a = length(plan_a.doppler_bins)
    shifts_a = zeros(Int, n_dop_a)

    # step 0: definitionally has_drift=false, shifts all 0
    @test Acquisition._fill_code_drift_shifts!(shifts_a, plan_a, 0,
        Acquisition.PassRows(length(shifts_a))) == false
    @test all(iszero, shifts_a)

    # step 7: doppler×step×T_coh×fs/chip_rate < 0.5 for every row at this grid →
    # rounds to 0. has_drift must STILL be false.
    @test Acquisition._fill_code_drift_shifts!(shifts_a, plan_a, 7,
        Acquisition.PassRows(length(shifts_a))) == false
    @test all(iszero, shifts_a)

    # End-to-end: dispatcher at step 7 must produce the same nim as a direct
    # call to the non-drift slice-5 kernel on the same CIM.
    cim_a = randn(ComplexF32, n_dop_a, plan_a.samples_per_code)
    nim_via_dispatch = zeros(Float32, n_dop_a, plan_a.samples_per_code)
    Acquisition._accumulate_noncoherent_integration_step!(nim_via_dispatch, copy(cim_a), plan_a, 7)

    # The plan's batched FFT plan is tile-shaped (the pipeline consumes one
    # column-block tile at a time), so the full-matrix reference uses the
    # per-column kernel — the batched/per-column parity is asserted separately
    # in the fused-kernel testsets above.
    nim_direct = zeros(Float32, n_dop_a, plan_a.samples_per_code)
    Acquisition._accumulate_fftshifted_power_pilot!(
        nim_direct, copy(cim_a), Acquisition._default_scratch(plan_a).col_buf,
        Acquisition._default_scratch(plan_a).col_fft_plan, plan_a.samples_per_code, n_dop_a)
    @test nim_via_dispatch ≈ nim_direct

    # (b) non-zero drift on the per-column path
    plan_b = plan_acquire(GPSL1CA(), 2.048e6Hz, [1];
        max_doppler_passes = 1, min_doppler_coverage = 12_000Hz,
        num_coherently_integrated_code_periods = 20,
        num_noncoherent_integrations = 8)
    n_dop_b = length(plan_b.doppler_bins)
    shifts_b = zeros(Int, n_dop_b)

    # step 0 is still has_drift=false even on the larger grid.
    @test Acquisition._fill_code_drift_shifts!(shifts_b, plan_b, 0,
        Acquisition.PassRows(length(shifts_b))) == false
    @test all(iszero, shifts_b)

    # step 7 must flip has_drift to true and normalise shifts to [0, spc).
    @test Acquisition._fill_code_drift_shifts!(shifts_b, plan_b, 7,
        Acquisition.PassRows(length(shifts_b))) == true
    @test any(!iszero, shifts_b)
    @test all(s -> 0 <= s < plan_b.samples_per_code, shifts_b)
end

@testset "Fused FFT+|x|²+fftshift kernel matches unfused pipeline" begin
    # The fused kernels must match the unfused
    # `column FFT -> |x|² -> _scatter_fftshift_accumulate!` chain they replace.
    # Run them on the same synthetic CIM and compare. The per-column
    # `_accumulate_fftshifted_power_pilot!` kernel only backs the full-matrix
    # reference dispatcher, so it is exercised here directly.
    Random.seed!(20260526)
    for (num_doppler_bins, samples_per_code) in [
        (64, 256),
        (321, 128),     # large num_doppler_bins
        (55, 64),       # odd num_doppler_bins (16.368 MHz / N_coh=5 maps here)
    ]
        cim_template = randn(ComplexF32, num_doppler_bins, samples_per_code)
        col_proto = zeros(ComplexF32, num_doppler_bins)
        col_fft_plan = plan_fft!(col_proto)
        fftshift_perm = [mod(r - 1 + num_doppler_bins ÷ 2, num_doppler_bins) + 1
                         for r in 1:num_doppler_bins]

        # Reference: unfused pipeline on a copy of the CIM.
        ref_acc = zeros(Float32, num_doppler_bins, samples_per_code)
        ref_buf = zeros(Float32, num_doppler_bins, samples_per_code)
        col_buf = zeros(ComplexF32, num_doppler_bins)
        Acquisition._accumulate_noncoherent_integration_pilot!(ref_buf, copy(cim_template),
            col_buf, col_fft_plan, samples_per_code)
        Acquisition._scatter_fftshift_accumulate!(ref_acc, ref_buf, fftshift_perm, samples_per_code)

        # Fused: per-column path.
        fused_acc = zeros(Float32, num_doppler_bins, samples_per_code)
        Acquisition._accumulate_fftshifted_power_pilot!(fused_acc, copy(cim_template),
            zeros(ComplexF32, num_doppler_bins), col_fft_plan,
            samples_per_code, num_doppler_bins)
        @test fused_acc ≈ ref_acc

        # Fused: transposed-tile path (production simple path), no drift.
        tile_t = permutedims(fft(cim_template, 1))
        fused_acc_t = zeros(Float32, num_doppler_bins, samples_per_code)
        Acquisition._accumulate_power_tile_t!(fused_acc_t, tile_t, samples_per_code,
            num_doppler_bins, zeros(Int, num_doppler_bins), false, 0,
            Acquisition.PassRows(num_doppler_bins))
        @test fused_acc_t ≈ ref_acc
    end
end

@testset "Column FFT accumulation — Tier 2: code delay and Doppler alias check" begin
    signal = GPSL1CA()
    sampling_frequency = 2.048e6Hz
    prn = 1
    # 1050 Hz: f_D*samples_per_code/sampling_frequency = 1.05 (non-integer → non-degenerate), 1050 mod 1000 = 50 Hz
    true_doppler = 1050Hz
    code_phase = 973.0  # tau = 1023 - 973 = 50 chips → tau_samples = round(50*2048/1023) = 100

    # num_coherently_integrated_code_periods=20 = one GPS bit period (num_bits=1, pilot path)
    plan = plan_acquire(signal, sampling_frequency, [prn];
        max_doppler_passes = 1, min_doppler_coverage = 10_000Hz, num_coherently_integrated_code_periods = 20)
    scratch = Acquisition._default_scratch(plan)
    # Full CIM materialised locally via the reference wrapper (production is tiled).
    cim = zeros(ComplexF32, plan.num_coherently_integrated_code_periods * plan.num_blocks, plan.samples_per_code)
    doppler_bin_spacing = step(plan.doppler_bins)
    tau_samples = round(Int, (get_code_length(signal) - code_phase) * plan.samples_per_code / get_code_length(signal))

    (; samples) = generate_test_signal(signal, prn;
        num_samples = 20 * plan.samples_per_code,
        carrier_doppler = true_doppler, code_phase = code_phase,
        sampling_frequency = sampling_frequency, intermediate_frequency = 0.0Hz, cn0 = 45)

    signal_f32 = ComplexF32.(samples)
    Acquisition._precompute_signal_block_ffts!(plan.signal_block_ffts, signal_f32,
        plan.samples_per_code, plan.num_blocks, plan.block_size,
        plan.num_coherently_integrated_code_periods, scratch.double_block_buf,
        plan.double_block_fft_plan)
    Acquisition._build_coherent_integration_matrix!(cim, plan.signal_block_ffts, plan.prn_conj_ffts[prn],
        plan.samples_per_code, plan.num_blocks, plan.block_size, plan.num_coherently_integrated_code_periods,
        scratch.corr_buf, scratch.double_block_bfft_plan)

    noncoherent_integration_matrix = zeros(Float32, plan.num_coherently_integrated_code_periods * plan.num_blocks, plan.samples_per_code)
    Acquisition._accumulate_noncoherent_integration_pilot!(noncoherent_integration_matrix, cim, scratch.col_buf,
        scratch.col_fft_plan, plan.samples_per_code)

    peak_row, peak_col = Tuple(argmax(noncoherent_integration_matrix))
    detected_doppler = plan.doppler_bins[plan.fftshift_perm[peak_row]]

    # 1. Only the one column block scrambled_block = (num_blocks - block_row) mod num_blocks
    # accumulates coherently; all other column blocks are noise-level (verified empirically).
    # block_row   = tau_samples ÷ block_size
    # fine_offset = tau_samples % block_size
    # Expected peak_col = scrambled_block * block_size + fine_offset + 1 (1-indexed).
    block_row        = tau_samples ÷ plan.block_size
    fine_offset      = tau_samples % plan.block_size
    scrambled_block  = mod(plan.num_blocks - block_row, plan.num_blocks)
    expected_peak_col = scrambled_block * plan.block_size + fine_offset + 1
    @test peak_col == expected_peak_col

    # 2. Detected Doppler must be a valid alias of true_doppler.
    # Alias period = sampling_frequency / samples_per_code = 1000 Hz (spacing between indistinguishable
    # Doppler bins in a single-step FM-DBZP column FFT).
    alias_period = plan.sampling_frequency / plan.samples_per_code  # 1000 Hz
    diff = mod((detected_doppler - true_doppler) / (1Hz), alias_period / (1Hz))
    diff_sym = min(diff, alias_period / (1Hz) - diff)
    @test diff_sym < doppler_bin_spacing / (1Hz)

    # 3. Verify += accumulation: a second call should double the peak value.
    peak_value_first = noncoherent_integration_matrix[peak_row, peak_col]
    Acquisition._accumulate_noncoherent_integration_pilot!(noncoherent_integration_matrix, cim, scratch.col_buf,
        scratch.col_fft_plan, plan.samples_per_code)
    @test noncoherent_integration_matrix[peak_row, peak_col] ≈ 2 * peak_value_first
end

@testset "Bit combination search — num_bits=2, no bit transitions in test signal" begin
    signal = GPSL1CA()
    sampling_frequency = 2.048e6Hz
    prn = 1
    true_doppler = 1500Hz

    # num_coherently_integrated_code_periods=40 → num_bits=2 (two GPS bit periods)
    plan = plan_acquire(signal, sampling_frequency, [prn];
        max_doppler_passes = 1, min_doppler_coverage = 10_000Hz, num_coherently_integrated_code_periods = 40, bit_edge_search_steps = 1, num_noncoherent_integrations = 1)
    scratch = Acquisition._default_scratch(plan)
    # Full CIM materialised locally via the reference wrapper (production is tiled).
    cim = zeros(ComplexF32, plan.num_coherently_integrated_code_periods * plan.num_blocks, plan.samples_per_code)
    num_doppler_bins = plan.num_coherently_integrated_code_periods * plan.num_blocks  # 640

    code_phase = 100.0
    tau_samples = round(Int, (get_code_length(signal) - code_phase) * plan.samples_per_code / get_code_length(signal))

    (; samples) = generate_test_signal(signal, prn;
        num_samples = plan.num_coherently_integrated_code_periods * plan.samples_per_code,
        carrier_doppler = true_doppler, code_phase = code_phase,
        sampling_frequency = sampling_frequency, intermediate_frequency = 0.0Hz, cn0 = 60)

    signal_f32 = ComplexF32.(samples)
    Acquisition._precompute_signal_block_ffts!(plan.signal_block_ffts, signal_f32,
        plan.samples_per_code, plan.num_blocks, plan.block_size,
        plan.num_coherently_integrated_code_periods, scratch.double_block_buf,
        plan.double_block_fft_plan)
    Acquisition._build_coherent_integration_matrix!(cim, plan.signal_block_ffts, plan.prn_conj_ffts[prn],
        plan.samples_per_code, plan.num_blocks, plan.block_size, plan.num_coherently_integrated_code_periods,
        scratch.corr_buf, scratch.double_block_bfft_plan)

    noncoherent_integration_matrix = zeros(Float32, num_doppler_bins, plan.samples_per_code)
    noncoherent_integration_buf = zeros(Float32, num_doppler_bins, plan.samples_per_code)
    Acquisition._sign_search_reference_step!(noncoherent_integration_buf, cim, plan, plan.sign_patterns_by_prn[prn],
        scratch.col_fft_plan)
    noncoherent_integration_matrix .+= noncoherent_integration_buf

    peak_row, peak_col = Tuple(argmax(noncoherent_integration_matrix))

    # 1. Code delay: expected peak column from tau_samples
    block_row         = tau_samples ÷ plan.block_size
    fine_offset       = tau_samples % plan.block_size
    scrambled_block   = mod(plan.num_blocks - block_row, plan.num_blocks)
    expected_peak_col = scrambled_block * plan.block_size + fine_offset + 1
    @test peak_col == expected_peak_col

    # 2. Doppler: FM-DBZP has alias ambiguity at alias_period = sampling_frequency/samples_per_code = 1000 Hz.
    # The detected bin must be a valid alias of the true Doppler.
    detected_doppler = plan.doppler_bins[peak_row]
    doppler_bin_spacing = step(plan.doppler_bins)
    alias_period = plan.sampling_frequency / plan.samples_per_code
    diff = mod((detected_doppler - true_doppler) / (1Hz), alias_period / (1Hz))
    diff_sym = min(diff, alias_period / (1Hz) - diff)
    @test diff_sym < doppler_bin_spacing / (1Hz)
end

@testset "Bit combination search — bit transition recovery" begin
    signal = GPSL1CA()
    sampling_frequency = 2.048e6Hz
    prn = 1
    true_doppler = 1050Hz  # 1050 mod 1000 = 50 Hz: non-degenerate

    plan = plan_acquire(signal, sampling_frequency, [prn];
        max_doppler_passes = 1, min_doppler_coverage = 10_000Hz, num_coherently_integrated_code_periods = 40, bit_edge_search_steps = 1, num_noncoherent_integrations = 1)
    scratch = Acquisition._default_scratch(plan)
    # Full CIM materialised locally via the reference wrapper (production is tiled).
    cim = zeros(ComplexF32, plan.num_coherently_integrated_code_periods * plan.num_blocks, plan.samples_per_code)
    num_doppler_bins = plan.num_coherently_integrated_code_periods * plan.num_blocks  # 640

    # Generate a clean signal, then negate the second half to simulate a bit
    # transition at code period 20.  With a perfect polarity flip, the pilot
    # path (naive sum over all 40 periods) cancels to ~0, whereas the bit
    # search with pattern (+1,−1) recombines both halves coherently.
    (; samples) = generate_test_signal(signal, prn;
        num_samples = plan.num_coherently_integrated_code_periods * plan.samples_per_code,
        carrier_doppler = true_doppler, code_phase = 100.0,
        sampling_frequency = sampling_frequency, intermediate_frequency = 0.0Hz, cn0 = 60)
    signal_flipped = ComplexF32.(samples)
    half = (plan.num_coherently_integrated_code_periods ÷ plan.num_bits) * plan.samples_per_code  # = 20 * 2048 = 40960
    signal_flipped[half+1:end] .*= -1

    Acquisition._precompute_signal_block_ffts!(plan.signal_block_ffts, signal_flipped,
        plan.samples_per_code, plan.num_blocks, plan.block_size,
        plan.num_coherently_integrated_code_periods, scratch.double_block_buf,
        plan.double_block_fft_plan)
    Acquisition._build_coherent_integration_matrix!(cim, plan.signal_block_ffts, plan.prn_conj_ffts[prn],
        plan.samples_per_code, plan.num_blocks, plan.block_size, plan.num_coherently_integrated_code_periods,
        scratch.corr_buf, scratch.double_block_bfft_plan)

    noncoherent_integration_data = zeros(Float32, num_doppler_bins, plan.samples_per_code)
    Acquisition._sign_search_reference_step!(noncoherent_integration_data, cim, plan, plan.sign_patterns_by_prn[prn],
        scratch.col_fft_plan)

    # Pilot path: no bit search → the two halves cancel → weaker peak
    noncoherent_integration_pilot = zeros(Float32, num_doppler_bins, plan.samples_per_code)
    Acquisition._accumulate_noncoherent_integration_pilot!(noncoherent_integration_pilot, cim, scratch.col_buf,
        scratch.col_fft_plan, plan.samples_per_code)

    # Bit search should recover a much stronger peak than naive pilot
    @test maximum(noncoherent_integration_data) > maximum(noncoherent_integration_pilot)

    # The detected Doppler (from the corrected peak) must be a valid alias
    peak_row, _ = Tuple(argmax(noncoherent_integration_data))
    detected_doppler = plan.doppler_bins[peak_row]
    doppler_bin_spacing = step(plan.doppler_bins)
    alias_period = plan.sampling_frequency / plan.samples_per_code
    diff = mod((detected_doppler - true_doppler) / (1Hz), alias_period / (1Hz))
    diff_sym = min(diff, alias_period / (1Hz) - diff)
    @test diff_sym < doppler_bin_spacing / (1Hz)
end

@testset "Bit edge search — bit_edge_search_steps=4 does not degrade strong signal" begin
    signal = GPSL1CA()
    sampling_frequency = 2.048e6Hz
    prn = 1
    # 3050 Hz: 3050/1000 = 3.05 (non-degenerate alias), 3050 mod 1000 = 50 Hz
    true_doppler = 3050Hz

    plan_no_search = plan_acquire(signal, sampling_frequency, [prn];
        max_doppler_passes = 1, min_doppler_coverage = 10_000Hz, num_coherently_integrated_code_periods = 40, bit_edge_search_steps = 1, num_noncoherent_integrations = 1)
    plan_with_search = plan_acquire(signal, sampling_frequency, [prn];
        max_doppler_passes = 1, min_doppler_coverage = 10_000Hz, num_coherently_integrated_code_periods = 40, bit_edge_search_steps = 4, num_noncoherent_integrations = 1)

    (; samples) = generate_test_signal(signal, prn;
        num_samples = 40 * 2048,
        carrier_doppler = true_doppler, code_phase = 100.0,
        sampling_frequency = sampling_frequency, intermediate_frequency = 0.0Hz, cn0 = 60)
    signal_f32 = ComplexF32.(samples)

    alias_period = plan_no_search.sampling_frequency / plan_no_search.samples_per_code  # 1000 Hz

    # Drive each plan end-to-end through acquire! and verify the detected
    # Doppler is a valid alias of the true Doppler. The simple-path N_nc=1
    # plan now goes through the fused FFT+|x|²+fftshift kernel, so we can't
    # poke at the unfused noncoherent matrix directly the way we used to.
    for plan in (plan_no_search, plan_with_search)
        result = only(acquire!(plan, signal_f32, [prn]; intermediate_frequency = 0.0Hz))
        detected_doppler = result.carrier_doppler
        doppler_bin_spacing = step(plan.doppler_bins)
        # FM-DBZP alias ambiguity: check detected Doppler is a valid alias
        diff = mod((detected_doppler - true_doppler) / (1Hz), alias_period / (1Hz))
        diff_sym = min(diff, alias_period / (1Hz) - diff)
        @test diff_sym < doppler_bin_spacing / (1Hz)
    end
end

@testset "Code drift correction — _apply_code_drift! shifts row by expected amount" begin
    signal = GPSL1CA()
    sampling_frequency = 2.048e6Hz
    plan = plan_acquire(signal, sampling_frequency, [1];
        max_doppler_passes = 1, min_doppler_coverage = 10_000Hz, num_coherently_integrated_code_periods = 40, bit_edge_search_steps = 1, num_noncoherent_integrations = 200)
    num_doppler_bins = plan.num_coherently_integrated_code_periods * plan.num_blocks  # 640

    # `_apply_code_drift!` now operates on a buffer in **sorted-Doppler** row order
    # (the sign-search kernels fold fftshift into their cell-write loops, so the
    # buf reaches `_apply_code_drift!` already in sorted order — see
    # `_sign_search_step_with_rotations!`). The per-row Doppler is therefore
    # `doppler_bins[row]` directly, no `fftshift_perm` lookup needed. To test
    # "shift at 7000 Hz Doppler" plant the spike at the sorted-Doppler bin for
    # 7 kHz.
    sorted_bin_7khz = findfirst(f -> abs(f / (1Hz) - 7000) < 1, plan.doppler_bins)

    doppler_hz_7khz       = plan.doppler_bins[sorted_bin_7khz] / (1Hz)    # ≈ 7000 Hz
    sampling_freq_hz_val  = plan.sampling_frequency / (1Hz)
    carrier_freq_hz_val   = get_center_frequency(plan.signal) / (1Hz)
    coherent_duration_s   = plan.num_coherently_integrated_code_periods * plan.samples_per_code / sampling_freq_hz_val  # 0.04 s
    expected_shift = round(Int, doppler_hz_7khz * 100 * coherent_duration_s * sampling_freq_hz_val / carrier_freq_hz_val)  # ≈ 36

    # Spike at (sorted_bin_7khz, 500) — all other entries zero
    noncoherent_integration_step0   = zeros(Float32, num_doppler_bins, plan.samples_per_code)
    noncoherent_integration_step100 = zeros(Float32, num_doppler_bins, plan.samples_per_code)
    noncoherent_integration_step0[sorted_bin_7khz, 500] = 1.0f0
    noncoherent_integration_step100[sorted_bin_7khz, 500] = 1.0f0

    Acquisition._apply_code_drift!(noncoherent_integration_step0, plan, 0)    # m=0: no change
    Acquisition._apply_code_drift!(noncoherent_integration_step100, plan, 100) # m=100: shift ≈ 36 samples

    _, peak_col_no_drift   = Tuple(argmax(noncoherent_integration_step0))
    _, peak_col_after_drift = Tuple(argmax(noncoherent_integration_step100))

    @test peak_col_no_drift == 500  # accumulation_step_index=0: no drift applied
    expected_col_after_drift = mod(500 + expected_shift - 1, plan.samples_per_code) + 1  # circular 1-indexed
    @test peak_col_after_drift == expected_col_after_drift
end

@testset "Non-coherent integration — detection probability increases and false alarm rate stays controlled" begin
    # At CN0=30 dB-Hz with 10ms coherent integration, M=1 rarely detects (~5%) but
    # M=8 almost always detects (>95%).  The CFAR threshold automatically adjusts for
    # M via num_noncoherent_integrations stored in the result, keeping P_fa ≈ pfa.
    #
    # Seed the global RNG so the noise arrays used for the false-alarm measurement
    # (below) are reproducible. Signal generation already takes explicit `seed=`
    # arguments; the noise calls use randn() which reads the global RNG.
    Random.seed!(20260423)
    signal = GPSL1CA()
    sampling_frequency = 2.048e6Hz
    prn = 1
    false_alarm_rate = 0.01
    num_trials = 100
    cn0 = 30.0
    num_coherent_periods = 10
    samples_per_code = 2048

    plan_ni1 = plan_acquire(signal, sampling_frequency, [prn];
        max_doppler_passes = 1, min_doppler_coverage = 10_000Hz,
        num_coherently_integrated_code_periods = num_coherent_periods,
        num_noncoherent_integrations = 1)
    plan_ni8 = plan_acquire(signal, sampling_frequency, [prn];
        max_doppler_passes = 1, min_doppler_coverage = 10_000Hz,
        num_coherently_integrated_code_periods = num_coherent_periods,
        num_noncoherent_integrations = 8)

    num_detections_ni1 = 0; num_detections_ni8 = 0; num_detections_ni8_wrong_threshold = 0
    num_false_alarms_ni1 = 0; num_false_alarms_ni8 = 0

    for seed in 1:num_trials
        (; signal_ni1) = (; signal_ni1 = generate_test_signal(signal, prn;
            num_samples = 1 * num_coherent_periods * samples_per_code,
            carrier_doppler = 1500Hz, code_phase = 100.0,
            sampling_frequency = sampling_frequency, intermediate_frequency = 0.0Hz,
            cn0 = cn0, seed = seed).samples)
        (; signal_ni8) = (; signal_ni8 = generate_test_signal(signal, prn;
            num_samples = 8 * num_coherent_periods * samples_per_code,
            carrier_doppler = 1500Hz, code_phase = 100.0,
            sampling_frequency = sampling_frequency, intermediate_frequency = 0.0Hz,
            cn0 = cn0, seed = seed).samples)

        result_ni1 = only(acquire!(plan_ni1, signal_ni1, [prn]))
        result_ni8 = only(acquire!(plan_ni8, signal_ni8, [prn]))

        num_detections_ni1 += is_detected(result_ni1; pfa = false_alarm_rate) ? 1 : 0
        num_detections_ni8 += is_detected(result_ni8; pfa = false_alarm_rate) ? 1 : 0
        threshold_ni1 = cfar_threshold(false_alarm_rate, get_num_cells(result_ni8); num_noncoherent_integrations = 1)
        num_detections_ni8_wrong_threshold += result_ni8.peak_to_noise_ratio > threshold_ni1 ? 1 : 0

        noise_ni1 = (randn(1 * num_coherent_periods * samples_per_code) .+ im .* randn(1 * num_coherent_periods * samples_per_code)) ./ sqrt(2)
        noise_ni8 = (randn(8 * num_coherent_periods * samples_per_code) .+ im .* randn(8 * num_coherent_periods * samples_per_code)) ./ sqrt(2)
        num_false_alarms_ni1 += is_detected(only(acquire!(plan_ni1, noise_ni1, [prn])); pfa = false_alarm_rate) ? 1 : 0
        num_false_alarms_ni8 += is_detected(only(acquire!(plan_ni8, noise_ni8, [prn])); pfa = false_alarm_rate) ? 1 : 0
    end

    prob_detect_ni1       = num_detections_ni1 / num_trials
    prob_detect_ni8       = num_detections_ni8 / num_trials
    prob_detect_ni8_wrong = num_detections_ni8_wrong_threshold / num_trials
    prob_false_alarm_ni1  = num_false_alarms_ni1 / num_trials
    prob_false_alarm_ni8  = num_false_alarms_ni8 / num_trials

    @test prob_detect_ni8 > prob_detect_ni1
    @test prob_detect_ni1 < 0.3
    @test prob_detect_ni8 > 0.7
    @test prob_false_alarm_ni1 < 3 * false_alarm_rate
    @test prob_false_alarm_ni8 < 3 * false_alarm_rate
    @test prob_detect_ni8_wrong < prob_detect_ni8
end

@testset "Bit transition at 0 Hz Doppler — bit search recovers same peak as no-transition signal" begin
    signal = GPSL1CA()
    sampling_frequency = 2.048e6Hz
    prn    = 1

    signal_no_transition = generate_test_signal(signal, prn;
        num_samples = 40 * 2048, carrier_doppler = 0Hz, code_phase = 0.0,
        sampling_frequency = sampling_frequency, intermediate_frequency = 0.0Hz, cn0 = 60, seed = 42).samples

    signal_with_transition = copy(signal_no_transition)
    signal_with_transition[20*2048+1:end] .*= -1

    plan = plan_acquire(signal, sampling_frequency, [prn];
        max_doppler_passes = 1, min_doppler_coverage = 10_000Hz, num_coherently_integrated_code_periods = 40, bit_edge_search_steps = 1, num_noncoherent_integrations = 1)
    scratch = Acquisition._default_scratch(plan)
    # Full CIM materialised locally via the reference wrapper (production is tiled).
    cim = zeros(ComplexF32, plan.num_coherently_integrated_code_periods * plan.num_blocks, plan.samples_per_code)
    num_doppler_bins = plan.num_coherently_integrated_code_periods * plan.num_blocks

    Acquisition._precompute_signal_block_ffts!(plan.signal_block_ffts, ComplexF32.(signal_no_transition),
        plan.samples_per_code, plan.num_blocks, plan.block_size,
        plan.num_coherently_integrated_code_periods, scratch.double_block_buf,
        plan.double_block_fft_plan)
    Acquisition._build_coherent_integration_matrix!(cim, plan.signal_block_ffts,
        plan.prn_conj_ffts[prn], plan.samples_per_code, plan.num_blocks, plan.block_size,
        plan.num_coherently_integrated_code_periods, scratch.corr_buf,
        scratch.double_block_bfft_plan)
    noncoherent_integration_no_transition = zeros(Float32, num_doppler_bins, plan.samples_per_code)
    Acquisition._accumulate_noncoherent_integration_pilot!(noncoherent_integration_no_transition, cim, scratch.col_buf,
        scratch.col_fft_plan, plan.samples_per_code)
    peak_no_transition = maximum(noncoherent_integration_no_transition)

    Acquisition._precompute_signal_block_ffts!(plan.signal_block_ffts, ComplexF32.(signal_with_transition),
        plan.samples_per_code, plan.num_blocks, plan.block_size,
        plan.num_coherently_integrated_code_periods, scratch.double_block_buf,
        plan.double_block_fft_plan)
    Acquisition._build_coherent_integration_matrix!(cim, plan.signal_block_ffts,
        plan.prn_conj_ffts[prn], plan.samples_per_code, plan.num_blocks, plan.block_size,
        plan.num_coherently_integrated_code_periods, scratch.corr_buf,
        scratch.double_block_bfft_plan)
    noncoherent_integration_with_transition = zeros(Float32, num_doppler_bins, plan.samples_per_code)
    Acquisition._sign_search_reference_step!(noncoherent_integration_with_transition, cim, plan, plan.sign_patterns_by_prn[prn],
        scratch.col_fft_plan)
    peak_with_transition = maximum(noncoherent_integration_with_transition)

    @test peak_with_transition ≈ peak_no_transition rtol = 0.1
end

@testset "Multiple bit transitions at 0 Hz Doppler — 3 bits with pattern +1 −1 +1" begin
    signal = GPSL1CA()
    sampling_frequency = 2.048e6Hz
    prn    = 1

    signal_no_transition = generate_test_signal(signal, prn;
        num_samples = 60 * 2048, carrier_doppler = 0Hz, code_phase = 0.0,
        sampling_frequency = sampling_frequency, intermediate_frequency = 0.0Hz, cn0 = 60, seed = 42).samples

    signal_with_transition = copy(signal_no_transition)
    signal_with_transition[20*2048+1:40*2048] .*= -1

    plan = plan_acquire(signal, sampling_frequency, [prn];
        max_doppler_passes = 1, min_doppler_coverage = 10_000Hz, num_coherently_integrated_code_periods = 60, bit_edge_search_steps = 1, num_noncoherent_integrations = 1)
    scratch = Acquisition._default_scratch(plan)
    # Full CIM materialised locally via the reference wrapper (production is tiled).
    cim = zeros(ComplexF32, plan.num_coherently_integrated_code_periods * plan.num_blocks, plan.samples_per_code)
    num_doppler_bins = plan.num_coherently_integrated_code_periods * plan.num_blocks

    Acquisition._precompute_signal_block_ffts!(plan.signal_block_ffts, ComplexF32.(signal_no_transition),
        plan.samples_per_code, plan.num_blocks, plan.block_size,
        plan.num_coherently_integrated_code_periods, scratch.double_block_buf,
        plan.double_block_fft_plan)
    Acquisition._build_coherent_integration_matrix!(cim, plan.signal_block_ffts,
        plan.prn_conj_ffts[prn], plan.samples_per_code, plan.num_blocks, plan.block_size,
        plan.num_coherently_integrated_code_periods, scratch.corr_buf,
        scratch.double_block_bfft_plan)
    noncoherent_integration_no_transition = zeros(Float32, num_doppler_bins, plan.samples_per_code)
    Acquisition._accumulate_noncoherent_integration_pilot!(noncoherent_integration_no_transition, cim, scratch.col_buf,
        scratch.col_fft_plan, plan.samples_per_code)
    peak_no_transition = maximum(noncoherent_integration_no_transition)

    Acquisition._precompute_signal_block_ffts!(plan.signal_block_ffts, ComplexF32.(signal_with_transition),
        plan.samples_per_code, plan.num_blocks, plan.block_size,
        plan.num_coherently_integrated_code_periods, scratch.double_block_buf,
        plan.double_block_fft_plan)
    Acquisition._build_coherent_integration_matrix!(cim, plan.signal_block_ffts,
        plan.prn_conj_ffts[prn], plan.samples_per_code, plan.num_blocks, plan.block_size,
        plan.num_coherently_integrated_code_periods, scratch.corr_buf,
        scratch.double_block_bfft_plan)
    noncoherent_integration_with_transition = zeros(Float32, num_doppler_bins, plan.samples_per_code)
    Acquisition._sign_search_reference_step!(noncoherent_integration_with_transition, cim, plan, plan.sign_patterns_by_prn[prn],
        scratch.col_fft_plan)
    peak_with_transition = maximum(noncoherent_integration_with_transition)

    @test peak_with_transition ≈ peak_no_transition rtol = 0.1
end

@testset "Tiled production pipeline matches materialised reference dispatcher (N_nc>1)" begin
    # The production multistep driver `_accumulate_prn_step_tiled!` builds one
    # column-block tile at a time and folds code drift into the destination
    # scatter; `_accumulate_noncoherent_integration_step!` is the retained
    # reference that materialises the full coherent matrix and runs the
    # historical kernel → `_apply_code_drift!` → max/accumulate pipeline. Both
    # must produce the same per-PRN accumulation matrix on every path.
    prn = 1
    cases = [
        # (label, plan, accumulation_step_index)
        # Simple path with non-zero drift (plan_b geometry from the
        # _fill_code_drift_shifts! testset: drift rounds non-zero at step 7).
        ("pilot+drift", plan_acquire(GPSL1CA(), 2.048e6Hz, [prn];
            max_doppler_passes = 1, min_doppler_coverage = 12_000Hz,
            num_coherently_integrated_code_periods = 20,
            num_noncoherent_integrations = 8, fft_flag = FFTL.ESTIMATE), 7),
        # Secondary-code rotation search with drift (L5I NH10).
        ("rotation+drift", plan_acquire(GPSL5I(), 10.24e6Hz, [prn];
            max_doppler_passes = 1, num_coherently_integrated_code_periods = 10,
            num_noncoherent_integrations = 4, fft_flag = FFTL.ESTIMATE), 3),
        # Rotation × bit polarities × bit-edge alignments, with drift.
        ("rotation+data+bitedge+drift", plan_acquire(GPSL5I(), 10.24e6Hz, [prn];
            max_doppler_passes = 1, num_coherently_integrated_code_periods = 20,
            bit_edge_search_steps = 2,
            num_noncoherent_integrations = 2, fft_flag = FFTL.ESTIMATE), 1),
        # Bit-transition search of a one-bit window, with drift.
        ("transition+drift", plan_acquire(GPSL1CA(), 2.048e6Hz, [prn];
            max_doppler_passes = 1, min_doppler_coverage = 12_000Hz,
            num_coherently_integrated_code_periods = 20, bit_edge_search_steps = 4,
            num_noncoherent_integrations = 8, fft_flag = FFTL.ESTIMATE), 7),
        # Rotation × bit transition (L5I, one 10 ms bit per window), with drift.
        ("rotation+transition+drift", plan_acquire(GPSL5I(), 10.24e6Hz, [prn];
            max_doppler_passes = 1, num_coherently_integrated_code_periods = 10, bit_edge_search_steps = 5,
            num_noncoherent_integrations = 3, fft_flag = FFTL.ESTIMATE), 2),
        # Bit + bit-edge search (max across alignments), no drift at step 0.
        ("bitedge", plan_acquire(GPSL1CA(), 2.048e6Hz, [prn];
            max_doppler_passes = 1, min_doppler_coverage = 10_000Hz,
            num_coherently_integrated_code_periods = 40, bit_edge_search_steps = 4,
            num_noncoherent_integrations = 2, fft_flag = FFTL.ESTIMATE), 0),
    ]
    for (label, plan, step_idx) in cases
        @testset "$label" begin
            scratch = Acquisition._default_scratch(plan)
            ndop = length(plan.doppler_bins)
            (; samples) = generate_test_signal(plan.signal, prn;
                num_samples = plan.num_coherently_integrated_code_periods * plan.samples_per_code,
                carrier_doppler = 1300Hz, code_phase = 210.7,
                sampling_frequency = plan.sampling_frequency, intermediate_frequency = 0.0Hz, cn0 = 45, seed = 11)
            plan.downconverted_samples .= ComplexF32.(samples)
            # One segment's slice of the plan's all-segment signal-FFT cache.
            seg_ffts = Acquisition._signal_block_ffts_for_step(plan, 1, 1)
            Acquisition._precompute_signal_block_ffts!(seg_ffts, plan.downconverted_samples,
                plan.samples_per_code, plan.num_blocks, plan.block_size,
                plan.num_coherently_integrated_code_periods, scratch.double_block_buf,
                plan.double_block_fft_plan)

            # Production: tiled driver.
            nim_tiled = zeros(Float32, ndop, plan.num_code_phase_bins)
            Acquisition._accumulate_prn_step_tiled!(nim_tiled, seg_ffts, plan, scratch, prn, step_idx, 1)

            # Reference: full CIM + materialised dispatcher.
            cim = zeros(ComplexF32, ndop, plan.samples_per_code)
            Acquisition._build_coherent_integration_matrix!(cim, seg_ffts,
                plan.prn_conj_ffts[prn], plan.samples_per_code, plan.num_blocks,
                plan.block_size, plan.num_coherently_integrated_code_periods,
                scratch.corr_buf, scratch.double_block_bfft_plan)
            nim_ref = zeros(Float32, ndop, plan.num_code_phase_bins)
            Acquisition._accumulate_noncoherent_integration_step!(nim_ref, cim, plan,
                scratch, prn, step_idx)

            @test nim_tiled ≈ nim_ref
            # Sanity: drift really fires where intended so the fold is exercised.
            if step_idx > 0
                shifts = zeros(Int, ndop)
                @test Acquisition._fill_code_drift_shifts!(shifts, plan, step_idx,
                    Acquisition.PassRows(length(shifts)))
            end
        end
    end
end

@testset "Sign-search tile kernel matches the per-column references (N_nc=1, streamed)" begin
    # Production computes each sign hypothesis as ONE Doppler FFT of the
    # sign-modulated transposed tile, or combines per-segment FFTs by Gray code
    # (`_sign_search_tile_power!`); the reference dispatcher FFTs each column per
    # hypothesis (`_sign_search_reference_step!`). With one pattern per rotation
    # the original per-column kernel (`_rotation_column!`: sub-block FFTs
    # combined with phase-ramped patterns, an independent algorithm) is checked
    # too. All are the same sums, so the surfaces must match to FFT rounding.
    prn = 1
    cases = [
        ("rotation", GPSL5I(), 10.24e6Hz, 10, 1),
        ("rotation+data", GPSL5I(), 10.24e6Hz, 20, 1),
        ("rotation+data+bitedge", GPSL5I(), 10.24e6Hz, 20, 2),
        ("rotation NH20 pilot", GPSL5Q(), 10.24e6Hz, 20, 1),
        ("rotation+transition", GPSL5I(), 10.24e6Hz, 10, 2),
        ("rotation+3 bits (Gray)", GPSL5I(), 10.24e6Hz, 40, 1),
        ("2 bits+bitedge", GPSL1CA(), 2.048e6Hz, 40, 4),
        ("3 bits", GPSL1CA(), 2.048e6Hz, 60, 1),
        ("3 bits+bitedge (Gray)", GPSL1CA(), 2.048e6Hz, 60, 5),
        ("4 bits (Gray)", GPSL1CA(), 2.048e6Hz, 80, 1),
    ]
    for (label, signal, fs, ncoh, edges) in cases
        @testset "$label" begin
            plan = plan_acquire(signal, fs, [prn];
                num_coherently_integrated_code_periods = ncoh,
                bit_edge_search_steps = edges, fft_flag = FFTL.ESTIMATE,
                max_doppler_passes = 1)   # the reference dispatcher needs one grid
            @test plan.bit_edge_search_steps == edges
            scratch = Acquisition._default_scratch(plan)
            ndop = length(plan.doppler_bins)
            (; samples) = generate_test_signal(signal, prn;
                num_samples = ncoh * plan.samples_per_code,
                carrier_doppler = 1270Hz, code_phase = 321.4,
                sampling_frequency = fs, intermediate_frequency = 0.0Hz, cn0 = 45, seed = 3)
            plan.downconverted_samples .= ComplexF32.(samples)
            plan.downconverted_samples[end ÷ 3:end] .*= -1   # a bit transition
            Acquisition._precompute_signal_block_ffts!(plan.signal_block_ffts, plan.downconverted_samples,
                plan.samples_per_code, plan.num_blocks, plan.block_size, ncoh,
                scratch.double_block_buf, plan.double_block_fft_plan)

            stored = zeros(Float32, ndop, plan.num_code_phase_bins)
            peak_power, peak_row, peak_col =
                Acquisition._acquire_prn_streamed!(plan, scratch, prn, stored)

            cim = zeros(ComplexF32, ndop, plan.samples_per_code)
            Acquisition._build_coherent_integration_matrix!(cim, plan.signal_block_ffts,
                plan.prn_conj_ffts[prn], plan.samples_per_code, plan.num_blocks,
                plan.block_size, ncoh, scratch.corr_buf, scratch.double_block_bfft_plan)
            ref = zeros(Float32, ndop, plan.num_code_phase_bins)
            Acquisition._accumulate_noncoherent_integration_step!(ref, cim, plan, scratch, prn, 0)

            @test maximum(abs.(stored .- ref)) <= 1e-5 * maximum(ref)
            # Not `argmax(stored) == argmax(ref)`: near-equal cells can order
            # differently under the two kernels' rounding.
            @test ref[argmax(stored)] >= (1 - 1e-5) * maximum(ref)
            if Acquisition._num_sign_hypotheses(Acquisition._sign_search_layout(plan)) == 1
                num_blocks = plan.num_blocks
                tiled = Acquisition.tile_phase_patterns(Acquisition.combined_phase_patterns(
                    plan.sign_patterns_by_prn[prn], ncoh), ndop)
                independent = zeros(Float32, ndop, plan.num_code_phase_bins)
                Acquisition._sign_search_step_with_rotations!(independent, cim,
                    zeros(ComplexF32, ndop), zeros(Float32, ndop), zeros(Float32, ndop),
                    scratch.col_fft_plan, plan.samples_per_code, ndop, ncoh, 1, num_blocks,
                    plan.block_size, 0, zeros(ComplexF32, ndop, ncoh),
                    Float32.(real.(tiled)), Float32.(imag.(tiled)))
                @test maximum(abs.(stored .- independent)) <= 1e-5 * maximum(independent)
            end
            @test (peak_row, peak_col) == Tuple(argmax(stored))
            @test peak_power == maximum(stored)
            # Streamed row sums are the stored surface's.
            @test scratch.row_sums_buf ≈ vec(sum(stored; dims = 2))

            # The column recompute (subsample interpolation without stored bins)
            # runs the same transform, so it reproduces stored cells exactly.
            col = zeros(Float32, ndop)
            for c in (peak_col, 1, plan.num_code_phase_bins)
                Acquisition._recompute_column_power!(col, plan, scratch, prn, c, 1)
                @test col == stored[:, c]
            end
        end
    end
end

@testset "Bit-transition search matches the per-column reference (N_nc=1, streamed)" begin
    # One-bit windows (num_bits == 1) search a sign flip at each candidate
    # bit edge with the tile kernel; the reference applies the same flip per
    # column with a plain column FFT (`_sign_search_reference_step!`).
    prn = 1
    for (label, ncoh, edges) in (("one bit period", 20, 5), ("sub-bit", 10, 10))
        @testset "$label" begin
            plan = plan_acquire(GPSL1CA(), 2.048e6Hz, [prn];
                num_coherently_integrated_code_periods = ncoh,
                bit_edge_search_steps = edges, fft_flag = FFTL.ESTIMATE,
                max_doppler_passes = 1)   # the reference dispatcher needs one grid
            @test plan.num_bits == 1
            @test plan.num_secondary_rotations == 1
            scratch = Acquisition._default_scratch(plan)
            ndop = length(plan.doppler_bins)
            (; samples) = generate_test_signal(GPSL1CA(), prn;
                num_samples = ncoh * plan.samples_per_code,
                carrier_doppler = 1270Hz, code_phase = 321.4,
                sampling_frequency = 2.048e6Hz, intermediate_frequency = 0.0Hz, cn0 = 45, seed = 3)
            plan.downconverted_samples .= ComplexF32.(samples)
            Acquisition._precompute_signal_block_ffts!(plan.signal_block_ffts, plan.downconverted_samples,
                plan.samples_per_code, plan.num_blocks, plan.block_size, ncoh,
                scratch.double_block_buf, plan.double_block_fft_plan)

            stored = zeros(Float32, ndop, plan.num_code_phase_bins)
            peak_power, peak_row, peak_col =
                Acquisition._acquire_prn_streamed!(plan, scratch, prn, stored)

            cim = zeros(ComplexF32, ndop, plan.samples_per_code)
            Acquisition._build_coherent_integration_matrix!(cim, plan.signal_block_ffts,
                plan.prn_conj_ffts[prn], plan.samples_per_code, plan.num_blocks,
                plan.block_size, ncoh, scratch.corr_buf, scratch.double_block_bfft_plan)
            ref = zeros(Float32, ndop, plan.num_code_phase_bins)
            Acquisition._accumulate_noncoherent_integration_step!(ref, cim, plan, scratch, prn, 0)

            @test maximum(abs.(stored .- ref)) <= 1e-5 * maximum(ref)
            @test (peak_row, peak_col) == Tuple(argmax(stored))
            @test peak_power == maximum(stored)
            # Streamed and recomputed columns agree exactly.
            col = zeros(Float32, ndop)
            Acquisition._recompute_column_power!(col, plan, scratch, prn, peak_col, 1)
            @test col == stored[:, peak_col]
        end
    end
end

@testset "Bit-transition search recovers the power a mid-window bit flip cancels" begin
    # GPS L1 C/A, a 20 ms window (one bit period) with the bit transition
    # exactly 10 code periods after the first code-period boundary: without
    # the search the two halves cancel at the true Doppler; with
    # bit_edge_search_steps = 10 one hypothesis flips there and the full
    # coherent power returns. Without a transition the search never loses
    # power (its no-transition hypothesis is the simple path's FFT).
    signal = GPSL1CA()
    fs = 2.048e6Hz
    prn = 1
    code_phase = 300.25
    true_doppler = 1250Hz
    spc = 2048
    common = (; min_doppler_coverage = 5000Hz,
        num_coherently_integrated_code_periods = 20, fft_flag = FFTL.ESTIMATE)
    plan_plain = plan_acquire(signal, fs, [prn]; common...)
    plan_search = plan_acquire(signal, fs, [prn]; common..., bit_edge_search_steps = 10)
    (; samples) = generate_test_signal(signal, prn; num_samples = 20 * spc,
        carrier_doppler = true_doppler, code_phase, sampling_frequency = fs, intermediate_frequency = 0.0Hz,
        cn0 = 42, seed = 7)
    first_boundary = round(Int, (1023 - code_phase) / 1023 * spc) + 1

    peak_power(r) = r.peak_to_noise_ratio * r.noise_power

    flipped = ComplexF32.(samples)
    flipped[first_boundary + 10 * spc:end] .*= -1
    plain = only(acquire!(plan_plain, flipped, [prn]; intermediate_frequency = 0.0Hz))
    search = only(acquire!(plan_search, flipped, [prn]; intermediate_frequency = 0.0Hz))
    # Without the search the peak sits on a side lobe of the cancelled
    # carrier, one Doppler bin off.
    @test plain.carrier_doppler != true_doppler
    @test search.carrier_doppler == true_doppler
    @test abs(search.code_phase - code_phase) < 0.5
    @test peak_power(search) > 2 * peak_power(plain)

    unflipped = ComplexF32.(samples)
    plain = only(acquire!(plan_plain, unflipped, [prn]; intermediate_frequency = 0.0Hz))
    search = only(acquire!(plan_search, unflipped, [prn]; intermediate_frequency = 0.0Hz))
    @test search.carrier_doppler == true_doppler
    @test peak_power(search) >= peak_power(plain) * (1 - 1e-6)
end

@testset "Rotation tile offset is the code-period boundary row of every column" begin
    # Row m of tile `col_block_idx` correlates with code block
    # `(m + col_block_idx) mod num_blocks` (`_build_coherent_tile_t!`) at every
    # code phase of the tile, so a code period starts on the rows where that
    # block is 0. The same row shift as `_rotation_column!` for every column.
    for (num_blocks, block_size) in ((1, 5), (2, 6), (3, 4), (10, 7))
        for col_block_idx in 0:num_blocks-1
            off = Acquisition._tile_row_offset(col_block_idx, num_blocks)
            for m in 0:3*num_blocks-1
                @test (mod(m + col_block_idx, num_blocks) == 0) ==
                      (mod(m - off, num_blocks) == 0)
            end
            for local_col in 1:block_size
                pc = col_block_idx * block_size + local_col - 1
                wrap_sample = Acquisition._fmdbzp_column_to_tau(pc, num_blocks, block_size)
                @test fld(wrap_sample, block_size) % num_blocks == off
            end
        end
    end
end

@testset "Streamed peak ties go to the lowest code phase, then the lowest rotation" begin
    # `_fold_tile_peaks` folds a tile's per-(code phase, rotation) maxima
    # code-phase-major — the order of the former per-column rotation kernel.
    samples_per_code = 100
    col_max = Float32[1 5; 5 1]          # (local code phase, rotation)
    col_max_row = [1 2; 3 4]
    @test Acquisition._fold_tile_peaks(col_max, col_max_row, 20, samples_per_code,
        -Inf32, 1, 1) == (5f0, 2, 20 + samples_per_code + 1)   # cp 1, rotation 1
    # A strictly larger running peak from an earlier tile is kept.
    @test Acquisition._fold_tile_peaks(col_max, col_max_row, 20, samples_per_code,
        5f0, 7, 3) == (5f0, 7, 3)
end

@testset "Multi-bit search fits partial bits of opposite sign at both window ends" begin
    # GPS L1 C/A, 40 ms window (2 bits) whose first bit edge is 5 code periods
    # in: a 5-period partial bit (+), a whole bit (−), a 15-period partial bit
    # (−). bit_edge_search_steps = 4 tries the edge at 0, 5, 10 and 15 periods
    # and every sign of the three segments, so the peak keeps the power of a
    # transition-free signal. (A cyclic model tying both partial bits to one
    # sign loses ≈ 2.5 dB here: amplitude (35 − 5) / 40.)
    signal = GPSL1CA()
    fs = 2.048e6Hz
    prn = 1
    code_phase = 300.25
    true_doppler = 1250Hz
    spc = 2048
    plan = plan_acquire(signal, fs, [prn]; min_doppler_coverage = 5000Hz,
        num_coherently_integrated_code_periods = 40, bit_edge_search_steps = 4,
        fft_flag = FFTL.ESTIMATE)
    (; samples) = generate_test_signal(signal, prn; num_samples = 40 * spc,
        carrier_doppler = true_doppler, code_phase, sampling_frequency = fs, intermediate_frequency = 0.0Hz,
        cn0 = 50, seed = 9)
    first_boundary = round(Int, (1023 - code_phase) / 1023 * spc) + 1
    peak_power(r) = r.peak_to_noise_ratio * r.noise_power

    clean = only(acquire!(plan, ComplexF32.(samples), [prn]; intermediate_frequency = 0.0Hz))
    flipped_signal = ComplexF32.(samples)
    flipped_signal[first_boundary + 5 * spc:end] .*= -1
    flipped = only(acquire!(plan, flipped_signal, [prn]; intermediate_frequency = 0.0Hz))
    @test flipped.carrier_doppler == clean.carrier_doppler
    @test abs(flipped.code_phase - code_phase) < 0.5
    @test peak_power(flipped) > 0.9 * peak_power(clean)
end

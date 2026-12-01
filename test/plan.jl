# test/plan.jl
# Tests for plan_acquire and PRN FFT precomputation

@testset "plan_acquire parameters — GPS L1 at 2.048 MHz" begin
    signal = GPSL1CA()
    sampling_frequency = 2.048e6Hz
    plan = plan_acquire(signal, sampling_frequency, [1];
        min_doppler_coverage = 10_000Hz, num_coherently_integrated_code_periods = 1, bit_edge_search_steps = 1, num_noncoherent_integrations = 1)

    @test plan.samples_per_code == 2048      # ceil(1023/1.023e6 * 2.048e6)
    @test plan.num_blocks == 32              # smallest divisor of 2048 >= ceil(20000/1000 + 2/1)=22 → 32
    @test plan.block_size == 64              # 2048÷32
    @test plan.num_coherently_integrated_code_periods == 1
    @test plan.num_bits == 1            # pilot/short: no bit search
    @test plan.bit_edge_search_steps == 1
    @test plan.num_noncoherent_integrations == 1
    @test length(plan.doppler_bins) == 32   # num_doppler_bins = 1*32
    @test step(plan.doppler_bins) ≈ 1000Hz  # doppler_bin_spacing_hz = 32000/32
    @test first(plan.doppler_bins) ≈ -16000Hz  # -doppler_coverage_hz/2
    # Both ends of the grid must reach the requested coverage
    @test last(plan.doppler_bins)  >= 10_000Hz
    @test first(plan.doppler_bins) <= -10_000Hz
end

@testset "plan_acquire parameters — GPS L1 multi-ms" begin
    signal = GPSL1CA()
    sampling_frequency = 2.048e6Hz
    # num_coherently_integrated_code_periods=40 → num_bits = 40÷20 = 2 bits
    plan = plan_acquire(signal, sampling_frequency, [1];
        min_doppler_coverage = 10_000Hz, num_coherently_integrated_code_periods = 40, bit_edge_search_steps = 4, num_noncoherent_integrations = 5)

    @test plan.samples_per_code == 2048
    # This window drifts by >0.1 chip, so even L1 benefits from narrow passes.
    @test plan.num_doppler_passes > 1
    @test any(!iszero, plan.code_doppler_shifts_per_period)
    @test plan.num_coherently_integrated_code_periods == 40
    @test plan.num_bits == 2            # 40 code periods / 20 code periods per GPS bit
    @test plan.bit_edge_search_steps == 4
    @test plan.num_noncoherent_integrations == 5
    @test length(plan.doppler_bins) == plan.num_doppler_passes * plan.doppler_bins_per_pass
    @test first(plan.doppler_bins) <= -10_000Hz
    @test last(plan.doppler_bins) >= 10_000Hz
    @test step(plan.doppler_bins) ≈ 25Hz    # 32000/1280
end

@testset "plan_acquire counts a bit's code periods when a code period is not a whole number of samples" begin
    # 2.0001 MHz gives 2000.1 samples per GPS L1 C/A code period; counting the bit
    # period from rounded sample counts came out at 19 code periods instead of 20.
    signal = GPSL1CA()
    for (num_coherently_integrated_code_periods, num_bits) in ((20, 1), (40, 2))
        plan = plan_acquire(signal, 2.0001e6Hz, [1]; num_coherently_integrated_code_periods,
            fft_flag = FFTL.ESTIMATE)
        @test plan.num_bits == num_bits
    end
end

@testset "plan_acquire counts a BeiDou GEO satellite's D2 bits" begin
    # B1I GEO satellites (PRN 1-5, 59-63) broadcast D2 at 500 bit/s, 2 code
    # periods per bit; the others broadcast D1 at 50 bit/s, 20 per bit.
    signal = BeiDouB1I()
    sampling_frequency = 4.092e6Hz
    plan_geo = plan_acquire(signal, sampling_frequency, [1, 2];
        num_coherently_integrated_code_periods = 4, use_secondary_code = false)
    @test plan_geo.num_bits == 2
    plan_meo = plan_acquire(signal, sampling_frequency, [6, 7];
        num_coherently_integrated_code_periods = 4, use_secondary_code = false)
    @test plan_meo.num_bits == 1
    # Within one D2 bit both agree on one bit per window.
    plan_mixed = plan_acquire(signal, sampling_frequency, [1, 6];
        num_coherently_integrated_code_periods = 2, use_secondary_code = false)
    @test plan_mixed.num_bits == 1
    # Beyond it they do not, and one plan cannot hold both.
    @test_throws ArgumentError plan_acquire(signal, sampling_frequency, [1, 6];
        num_coherently_integrated_code_periods = 4, use_secondary_code = false)
    # A window only the D2 bit period rejects still points at the mix, in any PRN order.
    for prns in ([1, 6], [6, 1])
        err = try
            plan_acquire(signal, sampling_frequency, prns;
                num_coherently_integrated_code_periods = 3, use_secondary_code = false)
        catch e
            e
        end
        @test err isa ArgumentError && occursin("Plan the GEO PRNs separately", err.msg)
    end
    # A GEO satellite's window must also span whole D2 bits.
    @test_throws ArgumentError plan_acquire(signal, sampling_frequency, [1];
        num_coherently_integrated_code_periods = 3, use_secondary_code = false)
end

@testset "plan_acquire searches a BeiDou GEO satellite without NH20" begin
    signal = BeiDouB1I()
    sampling_frequency = 4.092e6Hz
    # A GEO satellite carries no NH20 code, so its plan runs no rotation search,
    # while the other satellites' plan searches all 20 NH20 rotations.
    plan_geo_nh = plan_acquire(signal, sampling_frequency, [1, 2];
        num_coherently_integrated_code_periods = 4)
    @test plan_geo_nh.num_secondary_rotations == 1
    @test plan_geo_nh.num_code_phase_bins == plan_geo_nh.samples_per_code
    plan_meo_nh = plan_acquire(signal, sampling_frequency, [6, 7];
        num_coherently_integrated_code_periods = 20)
    @test plan_meo_nh.num_secondary_rotations == 20
    # One rotation search cannot cover both, in any PRN order …
    for prns in ([1, 6], [6, 1])
        err = try
            plan_acquire(signal, sampling_frequency, prns;
                num_coherently_integrated_code_periods = 20)
        catch e
            e
        end
        @test err isa ArgumentError && occursin("Plan the GEO PRNs separately", err.msg)
    end
    # … but without a rotation search they mix.
    @test plan_acquire(signal, sampling_frequency, [1, 6]).num_secondary_rotations == 1
end

@testset "plan_acquire plans no PRNs, a plan that searches nothing" begin
    # A receiver asks for PRNs none of which broadcasts the signal. The sign search
    # (rotations, bits) used to take its shared patterns from the first PRN and threw.
    for (signal, num_coherently_integrated_code_periods) in
            ((GPSL1CA(), 1), (GPSL1CA(), 40), (GPSL5I(), 10), (BeiDouB1I(), 20))
        plan = plan_acquire(signal, 10.23e6Hz, Int[]; num_coherently_integrated_code_periods)
        @test isempty(plan.prns)
        samples = zeros(ComplexF32, num_coherently_integrated_code_periods * plan.samples_per_code)
        @test isempty(acquire!(plan, samples, Int[]))
    end
end

@testset "get_num_coherently_integrated_code_periods finds the shortest accepted window" begin
    periods = get_num_coherently_integrated_code_periods
    # Bin spacing 1 / (N · 1 ms): sub-bit windows are free, longer ones span whole bits.
    @test periods(GPSL1CA(), [1]) == 1
    @test periods(GPSL1CA(), [1]; max_doppler_bin_spacing = 1000Hz) == 1
    @test periods(GPSL1CA(), [1]; max_doppler_bin_spacing = 100Hz) == 10
    @test periods(GPSL1CA(), [1]; max_doppler_bin_spacing = 50Hz) == 20
    @test periods(GPSL1CA(), [1]; max_doppler_bin_spacing = 30Hz) == 40
    # The rotation search needs whole secondary-code periods, also below a bit.
    @test periods(GPSL5I(), 1:32; max_doppler_bin_spacing = 200Hz) == 10
    @test periods(GPSL5I(), 1:32; max_doppler_bin_spacing = 200Hz, use_secondary_code = false) == 5
    @test periods(GPSL5Q(), [1]; max_doppler_bin_spacing = 100Hz) == 20
    # L1C-P's 1800-chip secondary code exceeds the rotation cap beyond one code period.
    @test periods(GPSL1C_P(), [1]; max_doppler_bin_spacing = 100Hz) == 1
    @test periods(GPSL1C_P(), [1]; max_doppler_bin_spacing = 50Hz) === nothing
    @test periods(GPSL1C_P(), [1]; max_doppler_bin_spacing = 50Hz,
        max_secondary_code_rotations = 1800) == 1800
    @test periods(GPSL1C_P(), [1]; max_doppler_bin_spacing = 50Hz, use_secondary_code = false) == 2
    # BeiDou GEO PRNs (D2 bits, no NH20) and the others share no window but each have one;
    # no PRNs stand for the signal's own, the others'.
    @test periods(BeiDouB1I(), 1:63; max_doppler_bin_spacing = 50Hz) === nothing
    @test periods(BeiDouB1I(), [1, 59]; max_doppler_bin_spacing = 300Hz) == 4
    @test periods(BeiDouB1I(), [6, 7]; max_doppler_bin_spacing = 300Hz) == 20
    @test periods(BeiDouB1I(), Int[]; max_doppler_bin_spacing = 300Hz) == 20
    # bit_edge_search_steps must divide the window and the bit period.
    @test periods(GPSL1CA(), [1]; max_doppler_bin_spacing = 500Hz, bit_edge_search_steps = 2) == 2
    @test periods(GPSL1CA(), [1]; max_doppler_bin_spacing = 50Hz, bit_edge_search_steps = 3) ===
          nothing
    @test_throws ArgumentError periods(GPSL1CA(), [1]; max_doppler_bin_spacing = 0Hz)
    # The plan takes the window, at a bin spacing no wider than asked for.
    num_coherently_integrated_code_periods = periods(GPSL1CA(), [1]; max_doppler_bin_spacing = 30Hz)
    plan = plan_acquire(GPSL1CA(), 2.048e6Hz, [1]; num_coherently_integrated_code_periods)
    @test step(plan.doppler_bins) <= 30Hz
end

@testset "plan_acquire_groups plans the PRNs no one plan can hold apart" begin
    plans = plan_acquire_groups(GPSL1CA(), 2.048e6Hz, 1:4; max_doppler_bin_spacing = 50Hz,
        num_noncoherent_integrations = 2)
    @test plans isa Tuple && length(plans) == 1
    @test only(plans).prns == 1:4
    @test only(plans).num_coherently_integrated_code_periods == 20
    @test only(plans).num_noncoherent_integrations == 2
    # BeiDou GEO PRNs get a plan of their own, in the order of each group's first PRN.
    geo, others = plan_acquire_groups(BeiDouB1I(), 4.092e6Hz, [1, 6, 7, 59];
        max_doppler_bin_spacing = 50Hz)
    @test geo.prns == [1, 59] && others.prns == [6, 7]
    @test geo.num_coherently_integrated_code_periods == 20 && geo.num_bits == 10
    @test geo.num_secondary_rotations == 1
    @test others.num_coherently_integrated_code_periods == 20 && others.num_bits == 1
    @test others.num_secondary_rotations == 20
    # At one code period, and wherever both kinds span the same bits without a rotation
    # search, GEO and other PRNs share a plan; at different windows they cannot.
    for (kwargs, num_periods) in (((;), (1,)), ((; max_doppler_bin_spacing = 1000Hz), (1,)),
            ((; max_doppler_bin_spacing = 500Hz, use_secondary_code = false), (2,)),
            ((; max_doppler_bin_spacing = 300Hz), (4, 20)))
        plans = plan_acquire_groups(BeiDouB1I(), 4.092e6Hz, [1, 6, 7, 59]; kwargs...)
        @test map(plan -> plan.num_coherently_integrated_code_periods, plans) == num_periods
        @test sort(reduce(vcat, [plan.prns for plan in plans])) == [1, 6, 7, 59]
    end
    @test plan_acquire_groups(GPSL1CA(), 2.048e6Hz, Int[]) == ()
    @test_throws ArgumentError plan_acquire_groups(GPSL1C_P(), 4.092e6Hz, [1];
        max_doppler_bin_spacing = 50Hz)
    @test_throws ArgumentError plan_acquire_groups(GPSL1CA(), 4e6Hz, [1];
        max_doppler_bin_spacing = 50Hz, num_coherently_integrated_code_periods = 5)
end

@testset "get_num_samples is what acquire! reads" begin
    plan = plan_acquire(GPSL1CA(), 5e6Hz, [1];
        num_coherently_integrated_code_periods = 2, num_noncoherent_integrations = 3)
    @test get_num_samples(plan) == 3 * 2 * 5000
    samples = zeros(ComplexF32, get_num_samples(plan))
    @test_throws ArgumentError acquire!(plan, samples[1:end-1], [1])
    @test only(acquire!(plan, samples, [1])).prn == 1
    # One buffer of the longest plan's samples serves plans of different windows.
    plans = plan_acquire_groups(BeiDouB1I(), 4.092e6Hz, [1, 6];
        max_doppler_bin_spacing = 300Hz)
    @test map(get_num_samples, plans) == (4 * 4092, 20 * 4092)
    samples = zeros(ComplexF32, maximum(get_num_samples, plans))
    @test [only(acquire!(plan, samples, plan.prns)).prn for plan in plans] == [1, 6]
end

@testset "plan_acquire stores secondary-code search configuration" begin
    # L1 C/A has no secondary code (L = 1) → rotation axis is a no-op.
    plan_l1 = plan_acquire(GPSL1CA(), 2.048e6Hz, [1];
        min_doppler_coverage = 10_000Hz, num_coherently_integrated_code_periods = 1)
    @test plan_l1.use_secondary_code == true
    @test plan_l1.max_secondary_code_rotations == 32
    @test plan_l1.num_secondary_rotations == 1

    # L5I with NH10 (L = 10) at N = 10 → rotation search is active.
    plan_l5 = plan_acquire(GPSL5I(), 10.24e6Hz, [1];
        min_doppler_coverage = 5_000Hz, num_coherently_integrated_code_periods = 10)
    @test plan_l5.use_secondary_code == true
    @test plan_l5.max_secondary_code_rotations == 32
    @test plan_l5.num_secondary_rotations == 10
    # Pre-allocated sign patterns: rotation_search_active ⇒ L columns per PRN.
    @test haskey(plan_l5.sign_patterns_by_prn, 1)
    @test size(plan_l5.sign_patterns_by_prn[1]) == (10, 10)

    # Opt-out: L5I with use_secondary_code = false → rotation axis collapses.
    plan_l5_optout = plan_acquire(GPSL5I(), 10.24e6Hz, [1];
        min_doppler_coverage = 5_000Hz, num_coherently_integrated_code_periods = 10,
        use_secondary_code = false)
    @test plan_l5_optout.use_secondary_code == false
    @test plan_l5_optout.num_secondary_rotations == 1
    # Opt-out collapses the dispatcher to the pilot fast path → no sign_search buffers.
    @test isempty(plan_l5_optout.sign_patterns_by_prn)
end

@testset "plan_acquire — secondary-code rotation length must divide N when N > L (pilot)" begin
    # L5I has L = 10. With N = 15: 15 > 10 and 15 % 10 ≠ 0 → must throw. We assert on a
    # keyword unique to the new rotation-divisibility check so this isn't satisfied
    # vicariously by the older bit divisibility throw (which would fire on signals
    # where has_data is true).
    err = try
        plan_acquire(GPSL5I(), 10.24e6Hz, [1];
            min_doppler_coverage = 1_000Hz, num_coherently_integrated_code_periods = 15)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    msg = sprint(showerror, err)
    @test occursin("secondary", lowercase(msg))   # unique to the new check
    @test occursin("15", msg)                     # current N
    @test occursin("10", msg)                     # L
end

@testset "plan_acquire — partial secondary period rejected (Doppler sign ambiguity, #68)" begin
    # Issue #68: GPS L5I has NH10 (L = 10). A partial-secondary-period coherent length
    # (e.g. N = 5, the user's natural 5 ms choice) makes the rotation search produce a
    # ±Doppler sign ambiguity — a near-equal mirror peak at -f whose sign flips at random
    # under noise. With use_secondary_code = true (the default), plan_acquire must reject
    # any N that is not a whole multiple of L > 1.
    err = try
        plan_acquire(GPSL5I(), 10.24e6Hz, [1];
            min_doppler_coverage = 1_000Hz, num_coherently_integrated_code_periods = 5)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    msg = sprint(showerror, err)
    @test occursin("secondary", lowercase(msg))
    @test occursin("5", msg)                       # offending N
    @test occursin("10", msg)                      # L
    @test occursin("68", msg)                       # references the issue
    # All three documented remedies are present in the message.
    @test occursin("num_coherently_integrated_code_periods", msg)
    @test occursin("num_noncoherent_integrations", msg)
    @test occursin("use_secondary_code", msg)

    # Full secondary period (N = L) is accepted, and opting out at the partial period is
    # accepted (no rotation search → no ambiguity).
    @test plan_acquire(GPSL5I(), 10.24e6Hz, [1];
        min_doppler_coverage = 1_000Hz,
        num_coherently_integrated_code_periods = 10).num_secondary_rotations == 10
    @test plan_acquire(GPSL5I(), 10.24e6Hz, [1];
        min_doppler_coverage = 1_000Hz, num_coherently_integrated_code_periods = 5,
        use_secondary_code = false).num_secondary_rotations == 1
end

@testset "plan_acquire — secondary-code search cap (L1C_P)" begin
    # L1C-P has L=1800 ≫ default cap of 32. With use_secondary_code=true (default) and
    # N > 1, plan_acquire must throw with an actionable message *before* allocating any
    # of the (very large at L1C-P sample rates) plan buffers.
    err = try
        plan_acquire(GPSL1C_P(), 25e6Hz, [1];
            min_doppler_coverage = 1_000Hz, num_coherently_integrated_code_periods = 2)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    msg = sprint(showerror, err)
    @test occursin("1800", msg)                                    # offending L
    @test occursin("32", msg)                                      # cap
    @test occursin("=2", msg) || occursin("= 2", msg)              # current N
    @test occursin("GPSL1C_P", msg) || occursin("L1C", msg)        # signal name
    # Three remedies — reduce N, raise the cap, or opt out
    @test occursin("num_coherently_integrated_code_periods", msg)
    @test occursin("max_secondary_code_rotations", msg)
    @test occursin("use_secondary_code", msg)
end

@testset "plan_acquire validation errors" begin
    signal = GPSL1CA()
    sampling_frequency = 2.048e6Hz
    # num_coherently_integrated_code_periods >= code_periods_per_bit (20) but not divisible by it
    @test_throws ArgumentError plan_acquire(signal, sampling_frequency, [1];
        num_coherently_integrated_code_periods = 30)
    # bit_edge_search_steps does not divide code_periods_per_bit (20)
    @test_throws ArgumentError plan_acquire(signal, sampling_frequency, [1];
        num_coherently_integrated_code_periods = 20, bit_edge_search_steps = 3)
    # bit_edge_search_steps > 1 only makes sense when num_coherently_integrated_code_periods > 1
    @test_throws ArgumentError plan_acquire(signal, sampling_frequency, [1];
        num_coherently_integrated_code_periods = 1, bit_edge_search_steps = 2)
    # Sub-bit window: bit_edge_search_steps must divide the window (10 code periods)
    @test_throws ArgumentError plan_acquire(signal, sampling_frequency, [1];
        num_coherently_integrated_code_periods = 10, bit_edge_search_steps = 4)
    # No bits → no bit edge to search
    @test_throws ArgumentError plan_acquire(GPSL5Q(), 10.24e6Hz, [1];
        num_coherently_integrated_code_periods = 20, bit_edge_search_steps = 2)
    # Other basic guard checks
    @test_throws ArgumentError plan_acquire(signal, sampling_frequency, [1];
        num_noncoherent_integrations = 0)
    @test_throws ArgumentError plan_acquire(signal, sampling_frequency, [1];
        num_coherently_integrated_code_periods = 0)
    @test_throws ArgumentError plan_acquire(signal, sampling_frequency, [1];
        bit_edge_search_steps = 0)
    # min_doppler_coverage > sampling_frequency/2 → no valid divisor → ArgumentError
    @test_throws ArgumentError plan_acquire(signal, sampling_frequency, [1];
        min_doppler_coverage = 1.1e6Hz)
end

@testset "PRN FFT precomputation" begin
    signal = GPSL1CA()
    sampling_frequency = 2.048e6Hz
    plan = plan_acquire(signal, sampling_frequency, [1, 2];
        min_doppler_coverage = 10_000Hz, num_coherently_integrated_code_periods = 1)
    double_block_size = 2 * plan.block_size

    @test haskey(plan.prn_conj_ffts, 1)
    @test haskey(plan.prn_conj_ffts, 2)
    @test size(plan.prn_conj_ffts[1]) == (double_block_size, plan.num_blocks)  # (128, 32): double_block_size=2*64, num_blocks=32
    @test size(plan.prn_conj_ffts[2]) == (double_block_size, plan.num_blocks)

    # PRNs 1 and 2 have different codes → different FFTs
    @test plan.prn_conj_ffts[1] != plan.prn_conj_ffts[2]

    # Each column should be conj(FFT) of a zero-padded block_size-length block.
    # Verify by manually computing PRN 1 block 0 FFT and comparing.
    code = gen_code(plan.samples_per_code, signal, 1, sampling_frequency, get_chip_rate(signal), 0.0)
    prn_block0 = zeros(ComplexF32, double_block_size)
    prn_block0[1:plan.block_size] .= ComplexF32.(code[1:plan.block_size])
    expected_fft = fft(prn_block0)
    @test plan.prn_conj_ffts[1][:, 1] ≈ conj.(expected_fft) atol = 1e-3
end

@testset "Sampling frequency compatibility — num_blocks uses smallest divisor of samples_per_code" begin
    # Previously failing frequencies where nextpow(2, min_blocks) did not divide samples_per_code.
    # Verifies that plan_acquire picks a valid num_blocks and that acquire
    # detects the signal with correct code phase at each sampling frequency.
    # min_num_blocks = ceil(2*5000/1000 + 2/5) = 11 (with N_coh=5, min_doppler_coverage=5000Hz).
    cases = [
        (2.048e6Hz, 16, 128),    # smallest divisor of 2048 >= 11
        (5e6Hz,     20, 250),    # divisors of 5000: …,10,20,…; smallest >= 11 is 20
        (10e6Hz,    16, 625),    # divisors of 10000: …,10,16,20,…; smallest >= 11 is 16
        (16.368e6Hz, 11, 1488),  # 11 itself is a divisor (16368 = 2⁴·3·11·31)
        (25e6Hz,    20, 1250),   # divisors of 25000: …,10,20,25,…; smallest >= 11 is 20
    ]
    signal      = GPSL1CA()
    prn         = 1
    code_phase  = 110.613261
    doppler_hz  = 1000Hz
    num_periods = 5

    for (sampling_frequency, expected_num_blocks, expected_block_size) in cases
        @testset "sampling_frequency=$(ustrip(Hz, sampling_frequency) / 1e6) MHz" begin
            samples_per_code = ceil(Int, get_code_period(signal) * sampling_frequency)
            plan = plan_acquire(signal, sampling_frequency, [prn];
                min_doppler_coverage = 5_000Hz, num_coherently_integrated_code_periods = num_periods, num_noncoherent_integrations = 1,
                max_doppler_passes = 1)

            @test plan.num_blocks * plan.block_size == samples_per_code
            @test plan.num_blocks  == expected_num_blocks
            @test plan.block_size  == expected_block_size

            (; samples) = generate_test_signal(signal, prn;
                num_samples   = num_periods * samples_per_code,
                carrier_doppler       = doppler_hz,
                code_phase    = code_phase,
                sampling_frequency = sampling_frequency,
                intermediate_frequency = 0.0Hz,
                cn0           = 45,
                seed          = 42)

            results = acquire(signal, ComplexF32.(samples), sampling_frequency, [prn];
                intermediate_frequency = 0.0Hz, min_doppler_coverage = 5_000Hz,
                num_coherently_integrated_code_periods = num_periods, num_noncoherent_integrations = 1)

            @test is_detected(only(results))
            @test abs(only(results).code_phase - code_phase) < 1.0
        end
    end
end

@testset "plan_acquire does not hold plan-level scratch duplicates" begin
    # Regression-lock: AcquisitionScratch owns all per-thread scratch buffers.
    # Any field re-added to AcquisitionPlan that duplicates an AcquisitionScratch
    # field re-introduces the per-plan RAM waste #60 removed.
    plan = plan_acquire(GPSL1CA(), 2.048e6Hz, [1];
        num_coherently_integrated_code_periods = 1)
    duplicated_fields = (
        :double_block_bfft_plan,
        :col_fft_plan,
        :coherent_tile,
        :coherent_tile_t,
        :col_max_buf,
        :col_max_row_buf,
        :doppler_fft_plan,
        :segment_tiles,
        :col_buf,
        :row_sums_buf,
        :col_power_buf,
        :double_block_buf,
        :corr_buf,
        :col_sums_buf,
        :code_drift_shifts,
    )
    for f in duplicated_fields
        @test !hasfield(typeof(plan), f)
    end

    # `downconverted_samples` deliberately lives ON the plan as a single instance: it is
    # filled before the per-PRN parallel loop, so a per-thread copy would be
    # pure waste ((nthreads-1) × segment_length × 8 bytes).
    @test hasfield(typeof(plan), :downconverted_samples)
    @test !hasfield(Acquisition.AcquisitionScratch, :downconverted_samples)

    # _default_scratch names the "thread 1 is the ambient scratch" convention.
    scratch = Acquisition._default_scratch(plan)
    @test scratch === plan.thread_scratch[1]
    @test scratch isa Acquisition.AcquisitionScratch
    for f in duplicated_fields
        @test hasfield(typeof(scratch), f)
    end
end

@testset "per-thread scratch never scales with samples_per_code (tiled pipeline)" begin
    # THE memory guarantee of the tiled pipeline: no per-thread buffer is
    # proportional to samples_per_code (or num_code_phase_bins). The largest
    # scratch member is the (num_doppler_bins × block_size) coherent tile —
    # num_blocks× smaller than the coherent matrix it replaced. With N threads
    # the old layout multiplied full surfaces by N; this lock keeps that from
    # coming back.
    cases = [
        # simple/pilot, N_nc = 1 (dominant wide-search config)
        plan_acquire(GPSL1CA(), 5e6Hz, [1]),
        # multistep simple
        plan_acquire(GPSL1CA(), 5e6Hz, [1]; num_noncoherent_integrations = 4),
        # bit + bit-edge search
        plan_acquire(GPSL1CA(), 2.048e6Hz, [1];
            min_doppler_coverage = 10_000Hz,
            num_coherently_integrated_code_periods = 40, bit_edge_search_steps = 4),
        # secondary-code rotation search (L5I NH10)
        plan_acquire(GPSL5I(), 10.24e6Hz, [1];
            num_coherently_integrated_code_periods = 10),
    ]
    for plan in cases
        # The tile holds one Doppler pass's grid.
        ndop = plan.pass_fft_bins
        for scratch in plan.thread_scratch
            @test size(scratch.coherent_tile) == (ndop, plan.block_size)
            # The transposed simple-path tile aliases the same memory.
            @test size(scratch.coherent_tile_t) == (plan.block_size, ndop)
            @test pointer(scratch.coherent_tile_t) == pointer(scratch.coherent_tile)
            # Nothing else may exceed the tile's column count except the
            # 1-D col_sums and — at N_nc>1 only — the per-slot accumulator
            # (bounded by min(threads, cores, num_prns) slots, never per PRN).
            # Gray-code segment tiles: at most one per bit segment.
            @test length(scratch.segment_tiles) <= plan.num_bits + 1
            @test all(t -> size(t) == (plan.block_size, ndop), scratch.segment_tiles)
            @test size(scratch.col_max_buf) == (plan.block_size, plan.num_secondary_rotations)
            # Rotation-search tiles are tile-sized, like the coherent tile.
            @test size(scratch.modulated_tile) ∈ ((0, 0), (plan.block_size, ndop))
            @test size(scratch.hypothesis_power) ∈ ((0, 0), (plan.block_size, ndop))
            # Row sums span the stitched grid of all Doppler passes.
            @test length(scratch.row_sums_buf) <= length(plan.doppler_bins)
            @test length(scratch.col_power_buf) <= ndop
            if plan.num_noncoherent_integrations == 1
                @test size(scratch.noncoherent_accumulator) == (0, 0)
            end
        end
    end

    # col_sums is the single spc_eff-length vector left, and only where it is
    # actually consumed: multistep extraction or the GlobalMean estimator.
    seq_plan = plan_acquire(GPSL1CA(), 5e6Hz, [1])
    @test isempty(Acquisition._default_scratch(seq_plan).col_sums_buf)
    seq_gm_plan = plan_acquire(GPSL1CA(), 5e6Hz, [1];
        noise_estimator = GlobalMeanNoiseEstimator())
    @test length(Acquisition._default_scratch(seq_gm_plan).col_sums_buf) ==
        seq_gm_plan.num_code_phase_bins
    multi_plan = plan_acquire(GPSL1CA(), 5e6Hz, [1]; num_noncoherent_integrations = 2)
    @test length(Acquisition._default_scratch(multi_plan).col_sums_buf) ==
        multi_plan.num_code_phase_bins
end

@testset "result_buffers are lazy — nothing unless store_power_bins=true" begin
    # Default acquire! (store_power_bins=false) must not allocate any per-PRN
    # result matrix. Only when the caller opts in does the slot fill in, and once
    # filled it stays cached for the next call (reuse contract).
    signal = GPSL1CA()
    sampling_frequency = 2.048e6Hz
    plan = plan_acquire(signal, sampling_frequency, [1, 2]; fft_flag = FFTL.ESTIMATE)
    @test all(b -> b === nothing, plan.result_buffers)

    (; samples) = generate_test_signal(signal, 1;
        num_samples = plan.samples_per_code, sampling_frequency = sampling_frequency,
        intermediate_frequency = 0.0Hz, cn0 = 45)
    sig = ComplexF32.(samples)

    # store_power_bins=false leaves the slots empty.
    acquire!(plan, sig, [1, 2]; intermediate_frequency = 0.0Hz, store_power_bins = false)
    @test all(b -> b === nothing, plan.result_buffers)

    # First store_power_bins=true call allocates and caches.
    results = acquire!(plan, sig, [1, 2]; intermediate_frequency = 0.0Hz, store_power_bins = true)
    @test all(b -> b isa Matrix{Float32}, plan.result_buffers)
    @test results[1].power_bins === plan.result_buffers[1]

    # Reuse contract: the second call must reuse the same buffer object.
    cached = plan.result_buffers[1]
    acquire!(plan, sig, [1, 2]; intermediate_frequency = 0.0Hz, store_power_bins = true)
    @test plan.result_buffers[1] === cached
end

@testset "sign-search scratch is 0x0 when the simple path is provably taken" begin
    # The routers take the simple/pilot path when num_bits == 1 &&
    # bit_edge_search_steps == 1 && no rotation search. Every other plan runs
    # the sign-search tile kernel, whose buffers are tile-sized.
    signal = GPSL1CA()
    sampling_frequency = 2.048e6Hz

    simple_plan = plan_acquire(signal, sampling_frequency, [1];
        num_coherently_integrated_code_periods = 1, bit_edge_search_steps = 1)
    @test simple_plan.num_bits == 1
    @test simple_plan.bit_edge_search_steps == 1
    # Every pool slot — not just slot 1.
    for t_scratch in simple_plan.thread_scratch
        @test size(t_scratch.modulated_tile) == (0, 0)
        @test size(t_scratch.hypothesis_power) == (0, 0)
        @test size(t_scratch.row_signs) == (0, 0)
        @test isempty(t_scratch.segment_tiles)
    end

    # (plan, hypotheses per rotation, Gray-code segment tiles)
    cases = [
        # Bit-transition search of a one-bit window: 1 + 4 transitions.
        (plan_acquire(signal, sampling_frequency, [1];
            num_coherently_integrated_code_periods = 20, bit_edge_search_steps = 5), 5, 0),
        # Two bits, aligned: 2 polarities, transformed directly.
        (plan_acquire(signal, sampling_frequency, [1]; min_doppler_coverage = 10_000Hz,
            num_coherently_integrated_code_periods = 40), 2, 0),
        # Two bits, 4 alignments: 2 + 3 × 4 (partial bits at both ends), direct.
        (plan_acquire(signal, sampling_frequency, [1]; min_doppler_coverage = 10_000Hz,
            num_coherently_integrated_code_periods = 40, bit_edge_search_steps = 4), 14, 0),
        # Four bits, aligned: 8 polarities over 4 segments → Gray code.
        (plan_acquire(signal, sampling_frequency, [1]; min_doppler_coverage = 10_000Hz,
            num_coherently_integrated_code_periods = 80), 8, 4),
        # Rotation search alone: one hypothesis per rotation.
        (plan_acquire(GPSL5I(), 10.24e6Hz, [1]; num_coherently_integrated_code_periods = 10), 1, 0),
        # Rotation × 2 bit polarities.
        (plan_acquire(GPSL5I(), 10.24e6Hz, [1]; num_coherently_integrated_code_periods = 20), 2, 0),
    ]
    for (plan, num_hypotheses, num_segment_tiles) in cases
        scratch = Acquisition._default_scratch(plan)
        ndop = plan.pass_fft_bins
        @test Acquisition._num_sign_hypotheses(Acquisition._sign_search_layout(plan)) == num_hypotheses
        @test size(scratch.modulated_tile) == (plan.block_size, ndop)
        @test size(scratch.hypothesis_power) ==
            (num_hypotheses > 1 ? (plan.block_size, ndop) : (0, 0))
        @test length(scratch.segment_tiles) == num_segment_tiles
        @test size(scratch.col_max_buf) == (plan.block_size, plan.num_secondary_rotations)
    end
end

@testset "N_nc=1 streams with no surface; N_nc>1 holds one surface per slot" begin
    # At num_noncoherent_integrations == 1 every power cell is produced
    # exactly once, so the result statistics are streamed per tile and NO
    # noncoherent power matrix exists anywhere — neither per PRN (that plan
    # field is gone) nor per thread.
    signal = GPSL1CA()
    sampling_frequency = 2.048e6Hz
    prns = collect(1:4)

    seq_plan = plan_acquire(signal, sampling_frequency, prns;
        num_coherently_integrated_code_periods = 1, num_noncoherent_integrations = 1)
    seq_scratch = Acquisition._default_scratch(seq_plan)
    @test !hasfield(typeof(seq_plan), :noncoherent_integration_matrices)
    @test !hasfield(Acquisition.AcquisitionScratch, :noncoherent_integration_buf)
    @test !hasfield(Acquisition.AcquisitionScratch, :sign_search_max_buf)
    @test size(seq_scratch.noncoherent_accumulator) == (0, 0)
    # Streaming stats live in a length-num_doppler_bins row-sum vector.
    @test length(seq_scratch.row_sums_buf) == length(seq_plan.doppler_bins)

    # N_nc>1: accumulation across segments genuinely needs a surface, but the
    # PRN-outer loop bounds it at ONE per scratch slot — min(threads, cores,
    # num_prns) surfaces total, never one per PRN — and no streaming row sums.
    multi_plan = plan_acquire(signal, sampling_frequency, prns;
        num_coherently_integrated_code_periods = 1, num_noncoherent_integrations = 2)
    multi_scratch = Acquisition._default_scratch(multi_plan)
    @test length(multi_plan.thread_scratch) <= length(prns)
    for t_scratch in multi_plan.thread_scratch
        @test size(t_scratch.noncoherent_accumulator) ==
            (length(multi_plan.doppler_bins), multi_plan.num_code_phase_bins)
    end
    @test isempty(multi_scratch.row_sums_buf)
    # The all-segment signal-FFT cache is the multistep trade: 16 bytes per
    # signal sample (2x the ComplexF32 signal), read-only shared across PRNs.
    @test size(multi_plan.signal_block_ffts, 2) ==
        multi_plan.num_noncoherent_integrations *
        multi_plan.num_coherently_integrated_code_periods * multi_plan.num_blocks
end

@testset "scratch pool: hard-capped, all slots built up front" begin
    # The per-thread scratch is a fixed pool of `min(nthreads, num_cores)` slots,
    # all materialised at construction (the size is known in plan_acquire). Slot 1
    # doubles as the ambient scratch. The footprint is hard-capped no matter how
    # often / from which threads acquire! is called — the Issue #60 guarantee a
    # long-running receiver relies on — and there is no first-acquire spike.
    signal = GPSL1CA()
    sampling_frequency = 2.048e6Hz
    prns = collect(1:4)

    plan = plan_acquire(signal, sampling_frequency, prns;
        num_coherently_integrated_code_periods = 1, num_noncoherent_integrations = 1)
    cap = min(Threads.nthreads(), max(1, Int(Acquisition.num_cores())), length(prns))

    # Pool is sized to the cap; all slots are free initially.
    @test length(plan.thread_scratch) == cap
    @test length(plan.scratch_free) == cap

    # All slots are built up front at full geometry — none are empty placeholders.
    expected = (length(plan.doppler_bins), plan.block_size)
    materialised(p) = count(s -> size(s.coherent_tile, 2) > 0, p.thread_scratch)
    @test materialised(plan) == cap
    for s in plan.thread_scratch
        @test size(s.coherent_tile) == expected
    end

    # Acquiring produces correct results and returns every slot to the pool.
    (; samples, carrier_doppler, code_phase) = generate_test_signal(signal, prns[1];
        num_samples = plan.samples_per_code,
        carrier_doppler = 1234Hz, code_phase = 100.0,
        sampling_frequency, intermediate_frequency = 0.0Hz, cn0 = 45)
    results = acquire!(plan, samples, prns; intermediate_frequency = 0.0Hz)
    @test length(results) == length(prns)
    # PRN 1 is the planted signal; it should acquire to the right cell.
    @test results[1].code_phase ≈ code_phase atol = 2.0
    @test abs(results[1].carrier_doppler / 1Hz - ustrip(Hz, carrier_doppler)) <
        ustrip(Hz, step(plan.doppler_bins))
    @test length(plan.scratch_free) == cap   # all slots released, none leaked

    # Cap is stable under repeated @spawn-driven calls — the scenario that makes
    # threadid()-indexed storage drift. Slot count and free list never change.
    for _ in 1:30
        fetch(Threads.@spawn acquire!(plan, samples, prns; intermediate_frequency = 0.0Hz))
    end
    @test length(plan.thread_scratch) == cap
    @test materialised(plan) == cap
    @test length(plan.scratch_free) == cap
end

@testset "max_blocking_time — cooperative preemption stride (#89)" begin
    signal = GPSL1CA()
    sampling_frequency = 2.048e6Hz
    prns = collect(1:4)
    base = (min_doppler_coverage = 10_000Hz, use_secondary_code = false,
            fft_flag = FFTL.ESTIMATE)

    # Default is off: today's behaviour, no yields anywhere.
    plan = plan_acquire(signal, sampling_frequency, prns; base...)
    @test plan.preempt_block_stride[] == 0

    # A bound is converted to a block stride, always within the loop it guards
    # (a PRN runs `num_blocks` code blocks per Doppler pass).
    num_prn_blocks(p) = p.num_blocks * p.num_doppler_passes
    for t in (1u"µs", 35u"µs", 70u"µs", 1u"ms")
        p = plan_acquire(signal, sampling_frequency, prns; base..., max_blocking_time = t)
        @test 1 <= p.preempt_block_stride[] <= num_prn_blocks(p)
    end

    # The stride is derived from a timing measurement, so its value in between is
    # a property of the machine, not of the code. Only the two clamp endpoints
    # are machine-independent — no code block takes less than a nanosecond, and
    # none takes a whole second — so pin the ends there and assert nothing
    # sharper in the middle than "inside the loop, and grows with the budget".
    @test plan_acquire(signal, sampling_frequency, prns; base...,
        max_blocking_time = 1u"ns").preempt_block_stride[] == 1
    @test plan_acquire(signal, sampling_frequency, prns; base...,
        max_blocking_time = 1u"s").preempt_block_stride[] == num_prn_blocks(plan)

    # Budgets decades apart, so calibration noise cannot reorder them.
    strides = [plan_acquire(signal, sampling_frequency, prns; base...,
                            max_blocking_time = t).preempt_block_stride[]
               for t in (1u"ns", 10u"µs", 1u"s")]
    @test all(s -> 1 <= s <= num_prn_blocks(plan), strides)
    @test issorted(strides)

    @test_throws ArgumentError plan_acquire(signal, sampling_frequency, prns; base...,
        max_blocking_time = 0u"µs")
    @test_throws ArgumentError plan_acquire(signal, sampling_frequency, prns; base...,
        max_blocking_time = -1u"µs")
    # Not a time quantity.
    @test_throws ArgumentError plan_acquire(signal, sampling_frequency, prns; base...,
        max_blocking_time = 100)
    @test_throws ArgumentError plan_acquire(signal, sampling_frequency, prns; base...,
        max_blocking_time = 100Hz)
end

@testset "max_blocking_time does not change results (#89)" begin
    signal = GPSL1CA()
    sampling_frequency = 2.048e6Hz
    prns = collect(1:4)
    # Both per-PRN kernels: streamed (N_nc == 1) and multistep (N_nc > 1).
    for n_nc in (1, 3)
        base = (min_doppler_coverage = 10_000Hz, use_secondary_code = false,
                num_noncoherent_integrations = n_nc, fft_flag = FFTL.ESTIMATE)
        plain = plan_acquire(signal, sampling_frequency, prns; base...)
        # Stride 1 — a yield after every single code block, the most disruptive
        # setting the knob can produce.
        preempt = plan_acquire(signal, sampling_frequency, prns; base...,
            max_blocking_time = 1u"ns")
        @test preempt.preempt_block_stride[] == 1

        Random.seed!(42)
        samples = ComplexF32.(randn(ComplexF64, plain.samples_per_code * n_nc))
        a = deepcopy(acquire!(plain, samples, prns; subsample_interpolation = true))
        b = acquire!(preempt, samples, prns; subsample_interpolation = true)
        @test all(x.carrier_doppler == y.carrier_doppler for (x, y) in zip(a, b))
        @test all(x.code_phase == y.code_phase for (x, y) in zip(a, b))
        @test all(x.cn0 == y.cn0 for (x, y) in zip(a, b))
        @test all(x.noise_power == y.noise_power for (x, y) in zip(a, b))
        @test all(x.peak_to_noise_ratio == y.peak_to_noise_ratio for (x, y) in zip(a, b))
        # Slots are still released even though the block-level yield fires while
        # the task holds one.
        @test length(preempt.scratch_free) == length(preempt.thread_scratch)
    end
end

@testset "_inner_fft_size pads to 2^a times at most two of {3, 5, 7}" begin
    # Radix-5 chains and large primes are padded away; already-fast sizes stay.
    @test Acquisition._inner_fft_size(250) == 256      # 2·5³
    @test Acquisition._inner_fft_size(1250) == 1280    # 2·5⁴ → 2⁸·5
    @test Acquisition._inner_fft_size(2046) == 2048    # 2·3·11·31
    @test Acquisition._inner_fft_size(6250) == 6272    # 2·5⁵ → 2⁷·7²
    @test Acquisition._inner_fft_size(400) == 400      # 2⁴·5²
    @test Acquisition._inner_fft_size(4096) == 4096
    for n in 2:2:5000
        m = Acquisition._inner_fft_size(n)
        @test m >= n
        @test Acquisition._num_odd_small_factors(m) <= 2
    end
    # plan_acquire uses it for the inner FFT
    plan = plan_acquire(GPSL1CA(), 5e6Hz, [1])
    @test size(plan.signal_block_ffts, 1) == Acquisition._inner_fft_size(2 * plan.block_size)
end

@testset "plan_acquire compiles the search upfront" begin
    # runtests.jl switches the warm-up off for speed; exercise it here.
    previous = Acquisition._PRECOMPILE_SEARCH[]
    Acquisition._PRECOMPILE_SEARCH[] = true
    try
        # Every warm-up signature must still match its kernel; `precompile`
        # returns false instead of throwing when one drifts, which would silently
        # bring the first-call compilation back. One plan per search path.
        for plan in (plan_acquire(GPSL1CA(), 5e6Hz, [1, 2]),
                     plan_acquire(GPSL1CA(), 5e6Hz, [1, 2]; num_noncoherent_integrations = 3),
                     plan_acquire(GPSL5I(), 10.24e6Hz, [1]; num_coherently_integrated_code_periods = 10),
                     # Doppler passes (issue #101), streamed and multistep.
                     plan_acquire(GPSL1CA(), 1.542e6Hz, [1, 2]),
                     plan_acquire(GPSL1CA(), 1.542e6Hz, [1, 2]; num_noncoherent_integrations = 3))
            @test Acquisition._precompile_search(plan) === true
        end
    finally
        Acquisition._PRECOMPILE_SEARCH[] = previous
    end
end

@testset "each scratch slot owns its FFT plans" begin
    # FFTL plans carry their own work buffers, so two tasks applying one plan at
    # once would race. Every per-PRN kernel takes its plans from the scratch slot
    # it claimed; that is only safe while no two slots share a plan object.
    # Needs a pool of >= 2 slots to bite (the 4-thread CI job).
    plan = plan_acquire(GPSL1CA(), 5e6Hz, collect(1:8))
    slots = plan.thread_scratch
    for f in (:double_block_bfft_plan, :col_fft_plan, :doppler_fft_plan,
              :coherent_tile, :corr_buf)
        for i in eachindex(slots), j in eachindex(slots)
            i < j || continue
            @test getfield(slots[i], f) !== getfield(slots[j], f)
        end
    end
end

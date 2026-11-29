# Precompile workload. A first `acquire` costs seconds of compilation (6.8 s for
# `Complex{Int16}` plus 1.6 s for a second sample type on a workstation, 3–4× that
# on embedded ARM) against a search of tens of milliseconds, paid by a live receiver
# on its first scan (GNSSReceiver.jl#107). This runs every `GNSSSignals` signal (the
# search specialises on the signal type) for `Complex{Int16}` and `ComplexF32`, plus
# a multi-period plan through `acquire!`, moving the cost into `Pkg.precompile`
# (~3 s per signal). FFTL kernels compile per transform shape, so a plan of another
# shape compiles in `plan_acquire` (~1–2 s, see `_precompile_search`).
using PrecompileTools: @setup_workload, @compile_workload

const _PRECOMPILE_SIGNALS = (
    GPSL1CA(),
    GPSL1C_D(),
    GPSL1C_P(),
    GPSL1C_P(TMBOC),
    GPSL2CM(),
    # GPS L2CL is left out: its 767 250-chip (1.5 s) code makes a search that takes
    # minutes, and a receiver acquires L2 on the 20 ms L2CM code anyway.
    GPSL5I(),
    GPSL5Q(),
    GalileoE1B(),
    GalileoE1B(CBOC),
    GalileoE1C(),
    GalileoE1C(CBOC),
    GalileoE5aI(),
    GalileoE5aQ(),
    GalileoE5aQP(),
    GalileoE5bI(),
    GalileoE5bQ(),
    GalileoE6B(),
    GalileoE6C(),
    BeiDouB1I(),
    BeiDouB1C_D(),
    BeiDouB1C_P(),
    BeiDouB2aI(),
    BeiDouB2aQ(),
    BeiDouB2bI(),
    BeiDouB3I(),
)

# 16 samples per chip at the 1.023 MHz chip rate, since TMBOC/CBOC/QMBOC need twelve
# times the chip rate; two per chip for the 5.115 and 10.23 MHz BPSK codes.
# Float64-valued like the `5e6Hz` a receiver passes, as the search specialises on the
# frequency's element type.
function _precompile_sampling_frequency(signal)
    chip_rate = get_chip_rate(signal)
    chip_rate <= 1.1e6Hz ? 16.0 * chip_rate : 2.0 * chip_rate
end

# One code period at `_precompile_sampling_frequency`: the shortest signal `acquire`
# accepts, with the same kernel shapes as any longer one.
function _precompile_signal(signal)
    sampling_frequency = _precompile_sampling_frequency(signal)
    num_samples = ceil(Int, get_code_period(signal) * sampling_frequency)
    (; samples) = generate_test_signal(
        signal,
        1;
        num_samples,
        sampling_frequency,
        intermediate_frequency = 0.0Hz,
        cn0 = 45dBHz,
        unit_noise_power = true,
    )
    ComplexF32.(samples), Complex{Int16}.(round.(samples .* 64)), sampling_frequency
end

@setup_workload begin
    signals = map(_precompile_signal, _PRECOMPILE_SIGNALS)
    @compile_workload begin
        for (signal, (signal_f32, signal_i16, sampling_frequency)) in
            zip(_PRECOMPILE_SIGNALS, signals)
            acquire(signal, signal_i16, sampling_frequency, [1, 2]; fft_flag = FFTL.ESTIMATE)
            acquire(signal, signal_f32, sampling_frequency, 1; fft_flag = FFTL.ESTIMATE)
        end
        # A receiver drives `acquire!` with its own plan, usually multi-period coherent.
        signal = GPSL1CA()
        signal_f32, signal_i16, sampling_frequency = signals[1]
        plan = plan_acquire(
            signal,
            sampling_frequency,
            [1, 2];
            num_coherently_integrated_code_periods = 2,
            fft_flag = FFTL.ESTIMATE,
        )
        results = acquire!(plan, vcat(signal_i16, signal_i16), [1, 2])
        acquire!(plan, vcat(signal_f32, signal_f32), [1])
        acquire!(plan, view(vcat(signal_f32, signal_f32), :), [1])
        is_detected(results[1])
    end
end

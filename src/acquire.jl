# src/acquire.jl — public API layer for FM-DBZP acquisition

"""
    _parabolic_interp(left, peak, right) -> Float64

Fractional offset, in bins from the peak bin, of the vertex of the parabola through
three samples around a discrete peak.
"""
function _parabolic_interp(left::Real, peak::Real, right::Real)
    denom = 2 * (2 * peak - left - right)
    iszero(denom) && return 0.0
    (right - left) / denom
end

# The (fft_size, num_coh*num_blocks) slice of the signal-block FFT cache for
# accumulation step `step_idx` of Doppler pass `pass_idx` (1-based, pass-major).
@inline function _signal_block_ffts_for_step(plan::AcquisitionPlan, step_idx::Int,
                                             pass_idx::Int)
    cols_per_segment = plan.num_coherently_integrated_code_periods * plan.num_blocks
    first_col = ((pass_idx - 1) * plan.num_noncoherent_integrations + step_idx - 1) *
                cols_per_segment
    view(plan.signal_block_ffts, :, first_col + 1 : first_col + cols_per_segment)
end

# Fill the signal-block FFT cache for every Doppler pass and accumulation step.
# Pass `k` downconverts by `intermediate_frequency + doppler_pass_offsets_hz[k]`,
# moving the band its FM-DBZP grid searches to baseband. The FFT temp comes from
# thread 1's scratch slot (`_default_scratch`).
function _fill_signal_block_ffts!(plan::AcquisitionPlan, samples, segment_length,
                                  intermediate_frequency_hz, sampling_frequency_hz)
    main_scratch = _default_scratch(plan)
    downconverted_samples = plan.downconverted_samples
    for pass_idx in 1:plan.num_doppler_passes
        pass_freq_hz = intermediate_frequency_hz + plan.doppler_pass_offsets_hz[pass_idx]
        for step_idx in 1:plan.num_noncoherent_integrations
            seg_start = (step_idx - 1) * segment_length + 1
            _downconvert!(downconverted_samples, samples, seg_start, segment_length, pass_freq_hz,
                sampling_frequency_hz)
            _precompute_signal_block_ffts!(
                _signal_block_ffts_for_step(plan, step_idx, pass_idx),
                downconverted_samples,
                plan.samples_per_code,
                plan.num_blocks,
                plan.block_size,
                plan.num_coherently_integrated_code_periods,
                main_scratch.double_block_buf,
                plan.double_block_fft_plan,
                plan.code_doppler_shifts_per_period[pass_idx],
                plan.code_doppler_phasors[pass_idx],
            )
        end
    end
    return plan.signal_block_ffts
end


"""
    acquire!(plan::AcquisitionPlan, samples, prns; intermediate_frequency=0.0Hz, subsample_interpolation=false, store_power_bins=false) -> Vector{AcquisitionResults}

Run FM-DBZP acquisition for `prns` with a pre-computed [`AcquisitionPlan`](@ref),
reusing its buffers.

# Arguments

  - `plan`: Pre-computed [`AcquisitionPlan`](@ref) (from [`plan_acquire`](@ref))
  - `samples`: Complex baseband signal samples
  - `prns`: PRN numbers to search (must be a subset of `plan.prns`)

# Keyword Arguments

  - `intermediate_frequency`: Intermediate frequency (default: `0.0Hz`)
  - `subsample_interpolation`: Refine code phase and Doppler below the grid resolution
    by parabolic interpolation (default: `false`)
  - `store_power_bins`: Copy the Doppler × code-phase power matrix into each result's
    `power_bins` (needed for plotting); otherwise `power_bins` is `nothing`
    (default: `false`)

# Returns

`Vector{AcquisitionResults}` ordered by `prns`, once the last PRN is done;
[`acquire_stream!`](@ref) yields each result as soon as its PRN finishes.

# See also

[`acquire_stream!`](@ref), [`acquire`](@ref), [`plan_acquire`](@ref)
"""
function acquire!(
    plan::AcquisitionPlan,
    samples,
    prns::AbstractVector{<:Integer};
    intermediate_frequency = 0.0Hz,
    subsample_interpolation::Bool = false,
    store_power_bins::Bool = false,
)
    segment_length = _validate_acquire_inputs(plan, samples, prns)
    # Throws `PlanInUseError` if a stream on this plan is still running.
    _claim_plan!(plan)
    try
        # Float64 regardless of the caller's number type, so one compiled search
        # (e.g. from the precompile workload) serves every caller.
        _acquire!(plan, samples, prns, segment_length, Float64(ustrip(Hz, intermediate_frequency)),
            subsample_interpolation, store_power_bins, nothing)
    finally
        _release_plan!(plan)
    end
end

# Argument checks shared by `acquire!` and `acquire_stream!`; returns the segment
# length. Runs on the caller's task so bad input throws at the call site, not later
# out of a stream's channel.
function _validate_acquire_inputs(plan::AcquisitionPlan, samples, prns)
    all(prn -> prn in plan.prns, prns) ||
        throw(ArgumentError("All requested PRNs must be in plan.prns. Got: $prns, available: $(plan.prns)"))

    segment_length = plan.num_coherently_integrated_code_periods * plan.samples_per_code
    num_segments = length(samples) ÷ segment_length

    num_segments >= plan.num_noncoherent_integrations ||
        throw(ArgumentError(
            "Got $(length(samples)) samples → $num_segments full segments of $segment_length, " *
            "but plan.num_noncoherent_integrations=$(plan.num_noncoherent_integrations). " *
            "Provide more samples."))
    return segment_length
end

# The search itself. `results_channel === nothing` is the batch API; otherwise each
# PRN's result is published as it finishes. Only `acquire_stream!` passes a channel,
# so the channel is never caller-supplied.
function _acquire!(plan::AcquisitionPlan, samples, prns, segment_length, intermediate_frequency_hz,
                   subsample_interpolation::Bool, store_power_bins::Bool, results_channel)
    sampling_frequency_hz = ustrip(Hz, plan.sampling_frequency)

    # N_nc == 1 reduces each tile straight into the result statistics, with no power
    # surface; N_nc > 1 needs an accumulated surface carried across segments.
    if plan.num_noncoherent_integrations == 1
        _acquire_sequential!(plan, samples, prns, segment_length, intermediate_frequency_hz,
            sampling_frequency_hz, subsample_interpolation, store_power_bins, results_channel)
    else
        _acquire_multistep!(plan, samples, prns, segment_length, intermediate_frequency_hz,
            sampling_frequency_hz, subsample_interpolation, store_power_bins, results_channel)
    end
end

"""
    acquire_stream!(plan::AcquisitionPlan, samples, prns; intermediate_frequency=0.0Hz, subsample_interpolation=false, store_power_bins=false, buffer_size=length(prns)) -> Channel{AcquisitionResults}

Streaming counterpart of [`acquire!`](@ref): start the search on its own task and
immediately return a `Channel` onto which each [`AcquisitionResults`](@ref) is `put!`
as soon as its PRN finishes (completion order), so tracking can start while other PRNs
are still being searched:

```julia
acquire_stream!(plan, samples, 1:32; intermediate_frequency) do results
    for result in results
        is_detected(result) && start_tracking(result)
    end
end
```

**Prefer the `do`-block form.** It stops the search however the block is left. A `for`
loop does not close the channel it iterates, so a `break` out of
`for result in acquire_stream!(...)` leaves the search running and holding the plan,
and the next search on it throws [`PlanInUseError`](@ref). Use the bare channel only
when the consumer outlives the block, and then drain or `close` it yourself.

The channel:

  - is **closed once the last PRN has been published**, so iteration ends on its own;
  - is closed *with* the search's exception if it throws, raising it out of the
    iteration instead of hanging the consumer;
  - has the plan's concrete result type as element type (type stable, no boxing).

On a 32-PRN GPS L1 C/A search at 2.048 MHz with 4 threads the first result arrives
after 0.09 ms instead of the 0.72 ms of the whole search, at no measurable throughput
cost.

# Arguments

  - `plan`: Pre-computed [`AcquisitionPlan`](@ref) (from [`plan_acquire`](@ref))
  - `samples`: Complex baseband signal samples. Read after this function returns, so
    it must stay unmodified until the channel closes.
  - `prns`: PRN numbers to search (must be a subset of `plan.prns`)

# Keyword Arguments

  - `intermediate_frequency`, `subsample_interpolation`, `store_power_bins`: as in
    [`acquire!`](@ref) (defaults: `0.0Hz`, `false`, `false`)
  - `buffer_size`: Capacity of the returned channel (default: `length(prns)`, so the
    search never waits for the consumer). With less, a chunk blocked in `put!` waits
    for the consumer without holding a scratch buffer, so other chunks keep searching;
    a consumer that stops reading eventually stalls the search.

# Returns

`Channel{AcquisitionResults{...}}`, one entry per PRN in `prns`, in completion order.

# Notes

  - **The plan is in use until the search finishes**: another `acquire!` /
    `acquire_stream!` on it throws [`PlanInUseError`](@ref). Iterating the channel to
    completion ends the search; the `do`-block form also ends it on `break`, `return`
    and exceptions.
  - **Abandoning a stream early** (channel-returning form): after `close`, the search
    unwinds at its next publish and may still hold the plan when `close` returns.
    Drain the channel instead, or use the `do`-block form, which waits.
  - With `store_power_bins = true` each `power_bins` aliases a plan-owned buffer that
    the next `acquire!` for the same PRN overwrites; copy it to keep it.

# See also

[`acquire!`](@ref), [`acquire_stream`](@ref), [`plan_acquire`](@ref)
"""
function acquire_stream!(
    plan::AcquisitionPlan,
    samples,
    prns::AbstractVector{<:Integer};
    intermediate_frequency = 0.0Hz,
    subsample_interpolation::Bool = false,
    store_power_bins::Bool = false,
    buffer_size::Int = length(prns),
)
    channel, _ = _start_acquire_stream(plan, samples, prns; intermediate_frequency,
        subsample_interpolation, store_power_bins, buffer_size)
    return channel
end

# Shared by both `acquire_stream!` forms. Returns the channel and the search task,
# which only the `do`-block form joins on.
function _start_acquire_stream(
    plan::AcquisitionPlan,
    samples,
    prns::AbstractVector{<:Integer};
    intermediate_frequency = 0.0Hz,
    subsample_interpolation::Bool = false,
    store_power_bins::Bool = false,
    buffer_size::Int = length(prns),
)
    # Copied: the search task reads `prns` after this call returns.
    prns_vec = collect(Int, prns)
    # Validate and convert units on the caller's task, so a bad PRN or a unitless
    # `intermediate_frequency` throws here rather than out of the iteration.
    segment_length = _validate_acquire_inputs(plan, samples, prns_vec)
    intermediate_frequency_hz = Float64(ustrip(Hz, intermediate_frequency))   # see `acquire!`
    # Held until the search task finishes, not until this call returns.
    _claim_plan!(plan)
    try
        # The exact type the search produces: no boxing, type stable in `plan`.
        channel = Channel{eltype(plan.acq_results_buf)}(buffer_size)
        search = Threads.@spawn try
            _acquire!(plan, samples, prns_vec, segment_length, intermediate_frequency_hz,
                subsample_interpolation, store_power_bins, channel)
        finally
            _release_plan!(plan)
        end
        # Closes the channel when the search finishes, with its exception if it failed.
        bind(channel, search)
        return channel, search
    catch
        # Nothing was spawned to release the claim (e.g. negative `buffer_size`).
        _release_plan!(plan)
        rethrow()
    end
end

"""
    acquire_stream!(f::Function, plan::AcquisitionPlan, samples, prns; kwargs...)

Scoped form of [`acquire_stream!`](@ref): runs `f(results)` on the result channel and
stops the search when `f` returns, however it returns. The recommended way to consume
a stream and the only one safe to leave early (see the channel-returning form).

```julia
acquire_stream!(plan, samples, 1:32; intermediate_frequency) do results
    for result in results
        is_detected(result) && break     # the search is stopped, the plan is free
    end
end
```

Returns whatever `f` returns. Takes the same keyword arguments as the channel-returning
[`acquire_stream!`](@ref).

# See also

[`acquire_stream!`](@ref), [`acquire_stream`](@ref), [`acquire!`](@ref)
"""
function acquire_stream!(
    f::Function,
    plan::AcquisitionPlan,
    samples,
    prns::AbstractVector{<:Integer};
    intermediate_frequency = 0.0Hz,
    subsample_interpolation::Bool = false,
    store_power_bins::Bool = false,
    buffer_size::Int = length(prns),
)
    channel, search = _start_acquire_stream(plan, samples, prns; intermediate_frequency,
        subsample_interpolation, store_power_bins, buffer_size)
    completed = false
    try
        result = f(channel)
        completed = true
        return result
    finally
        _stop_acquire_stream!(plan, channel, search, completed)
    end
end

# Stop a stream and wait for the plan to be free again.
#
# Cancellation is a flag, checked between PRNs, so the search task returns normally.
# The channel must be drained (results discarded) because a chunk blocked in `put!`
# cannot see the flag until its `put!` completes; `bind` closes the channel when the
# task exits, ending the drain.
#
# `propagate` is false when unwinding from the consumer's exception, which must not
# be replaced by a failure from the search.
function _stop_acquire_stream!(plan::AcquisitionPlan, channel::Channel, search::Task,
                               propagate::Bool)
    plan.cancelled[] = true
    try
        for _ in channel
        end
        wait(search)
    catch
        propagate && rethrow()
    end
    # The next `_claim_plan!` clears the flag, so this need not race the search task.
    return nothing
end

# Fill `downconverted_samples` with one downconverted code segment starting at `seg_start`.
#
# The carrier phasor is a Float64 recurrence re-anchored with an exact `sincos` every
# `_DOWNCONVERT_ANCHOR` samples: ~2× cheaper than a `sincos` per sample (this runs
# once per Doppler pass) and within ~1e-7 of the exact phasor, whereas a Float32
# phase `index × step` drifts (0.02 at a 250 kHz IF over 20k samples).
function _downconvert!(downconverted_samples, samples, seg_start, segment_length, intermediate_frequency_hz, sampling_frequency_hz)
    if iszero(intermediate_frequency_hz)
        downconverted_samples .= ComplexF32.(view(samples, seg_start:seg_start + segment_length - 1))
    else
        phase_step = -2π * intermediate_frequency_hz / sampling_frequency_hz
        s1, c1 = sincos(phase_step)
        rotation = ComplexF64(c1, s1)
        @inbounds for chunk_start in 0:_DOWNCONVERT_ANCHOR:segment_length-1
            s0, c0 = sincos(phase_step * (seg_start - 1 + chunk_start))
            phasor = ComplexF64(c0, s0)
            for sample_idx in chunk_start+1:min(chunk_start + _DOWNCONVERT_ANCHOR, segment_length)
                downconverted_samples[sample_idx] =
                    ComplexF32(ComplexF64(samples[seg_start + sample_idx - 1]) * phasor)
                phasor *= rotation
            end
        end
    end
end

const _DOWNCONVERT_ANCHOR = 256

# Cooperative preemption (#89). Julia never takes a thread from a running task, so
# without yields each chunk is one uninterruptible region (~1 ms at 8 threads and
# 32 PRNs: the whole epoch budget of a co-resident 1 kHz tracking loop).
# `plan.preempt_block_stride` (from `plan_acquire(; max_blocking_time)`) bounds it;
# `0`, the default, means unbounded. Two yield points:
#
#   * `_maybe_yield_block`, every `stride` code blocks within a PRN. It yields while
#     HOLDING a scratch slot, which is safe only because there are never more chunks
#     than slots (`_foreach_prn_chunk`). It skips the final block, which
#     `_maybe_yield_prn` covers.
#   * `_maybe_yield_prn`, between PRNs of a chunk, outside the claim; without it
#     the gap between yields could reach twice the stride.
#
# Reserving a thread instead was measured and lost: ~15% throughput at 8 threads
# and ~22% at 4, paid even when idle, and it must know how many other tasks run
# (with two tracking channels a one-thread reserve is worse than nothing).
#
# `block_idx` counts code blocks across Doppler passes (`(pass_idx - 1) *
# num_blocks + col_block_idx`), so the stride holds across pass boundaries.
@inline function _maybe_yield_block(plan::AcquisitionPlan, block_idx::Int)
    stride = plan.preempt_block_stride[]
    stride == 0 && return nothing
    block_idx == plan.num_blocks * plan.num_doppler_passes - 1 && return nothing
    (block_idx + 1) % stride == 0 && yield()
    return nothing
end

# Takes the stride, not the plan: a spawned chunk closure capturing the large
# immutable `AcquisitionPlan` would inline all ~300 bytes of it. The stride is
# fixed after `plan_acquire`, so reading it once per `acquire!` is equivalent.
@inline function _maybe_yield_prn(preempt_block_stride::Int, is_last::Bool)
    (iszero(preempt_block_stride) || is_last) && return nothing
    yield()
    return nothing
end

# Run `f(result_idx)` over `idxs` in contiguous chunks, one per scratch slot
# (`min(nthreads, num_cores, num_prns)`), so `_claim_scratch!` never waits.
#
# Uses `Threads.@spawn`, not Polyester's `@batch per=core`: Polyester pins spinning,
# non-yielding workers to threads 2..nthreads() outside Julia's threadpools, which
# starves a co-resident soft-real-time loop (e.g. tracking feeding a hardware
# correlator) for the whole acquisition, and lets such a loop stall `@batch` in turn.
#
# The LAST chunk runs inline on the calling task, which has just filled the
# signal-block FFT cache and so has it hot; spawning every chunk costs ~10% on
# single-PRN calls, growing with the cache (2 ms on a 20 ms coherent acquire! at
# 5 MHz). One chunk is a plain inline call: no task, no `@sync`, no allocation.
#
# With a channel (`acquire_stream!`), chunks `put!` their results concurrently, so
# it must be a thread-safe multi-producer queue like `Base.Channel`; an SPSC ring
# buffer would be corrupted.
@inline function _foreach_prn_chunk(
    f::F,
    plan::AcquisitionPlan,
    idxs,
    results,
    channel,
) where {F}
    n = length(idxs)
    n == 0 && return nothing
    chunk_len = cld(n, min(length(plan.thread_scratch), n))
    nchunks = cld(n, chunk_len)
    lo = first(idxs)
    stride = plan.preempt_block_stride[]
    emit = _prn_emitter(results, channel)
    # Not `plan`, as for `stride`; the `Atomic` captures as one pointer.
    cancelled = plan.cancelled
    if isone(nchunks)
        _run_prn_chunk(f, emit, stride, cancelled, lo:last(idxs))
        return nothing
    end
    local inline_err = nothing
    @sync begin
        for c in 1:(nchunks - 1)
            let chunk = (lo + (c - 1) * chunk_len):(lo + c * chunk_len - 1)
                Threads.@spawn _run_prn_chunk(f, emit, stride, cancelled, chunk)
            end
        end
        # Throwing out of `@sync` skips its join, leaving spawned chunks writing
        # the plan's buffers after return. So the inline chunk returns its
        # exception (e.g. `emit` into a closed channel), rethrown once all joined.
        inline_err = _run_prn_chunk_catching(f, emit, stride, cancelled,
            (lo + (nchunks - 1) * chunk_len):last(idxs))
    end
    # A spawned chunk that failed has already surfaced out of `sync_end` above.
    inline_err === nothing || throw(inline_err)
    return nothing
end

_run_prn_chunk_catching(f::F, emit::E, stride::Int, cancelled, chunk) where {F,E} =
    try
        _run_prn_chunk(f, emit, stride, cancelled, chunk)
        nothing
    catch err
        err
    end

# One chunk of the PRN loop: `f(result_idx)` computes and stores the result,
# `emit(result_idx)` publishes it. A separate function so the spawned task body
# stays a plain call.
#
# `emit` runs outside `f`'s scratch claim, so a `put!` blocked on a full channel
# never holds a slot.
#
# The cancellation check precedes `f` so an abandoned stream stops at the next PRN
# boundary rather than after one more search. For the batch API it is one relaxed
# atomic load per PRN against a ~90 µs search.
@inline function _run_prn_chunk(f::F, emit::E, preempt_block_stride::Int, cancelled,
                                chunk) where {F,E}
    for result_idx in chunk
        cancelled[] && break
        f(result_idx)
        emit(result_idx)
        _maybe_yield_prn(preempt_block_stride, result_idx == last(chunk))
    end
    return nothing
end

# Publishing step of `_run_prn_chunk`; the batch API's `_no_emit` compiles away.
_no_emit(::Int) = nothing
_prn_emitter(results, ::Nothing) = _no_emit
# Bounds-checked deliberately: the next search `resize!`s `results`, so a lifetime
# bug becomes a `BoundsError`, not a wild load. Free against the search itself.
_prn_emitter(results, channel) = result_idx -> put!(channel, results[result_idx])

# Multistep path (N_nc > 1), PRN-outer: the signal-block FFTs of ALL segments are
# computed once, then each chunk carries one PRN through every accumulation step in
# its scratch slot's accumulator and extracts the result. This bounds live power
# surfaces by the slot count rather than one per PRN, with no per-step barriers.
function _acquire_multistep!(plan, samples, prns, segment_length, intermediate_frequency_hz,
                              sampling_frequency_hz, subsample_interpolation, store_power_bins,
                              results_channel)
    _fill_signal_block_ffts!(plan, samples, segment_length, intermediate_frequency_hz, sampling_frequency_hz)

    results = resize!(plan.acq_results_buf, length(prns))
    chip_rate_hz = ustrip(Hz, get_chip_rate(plan.signal))
    code_length = get_code_length(plan.signal)
    code_period = get_code_period(plan.signal)
    num_doppler_bins = length(plan.doppler_bins)
    doppler_step = step(plan.doppler_bins)
    _foreach_prn_chunk(plan, eachindex(prns), results, results_channel) do result_idx
        _acquire_one_multistep!(plan, results, prns, result_idx, samples,
            intermediate_frequency_hz, sampling_frequency_hz, chip_rate_hz, code_length,
            code_period, num_doppler_bins, doppler_step,
            subsample_interpolation, store_power_bins)
    end
    return results
end

# One PRN of the multistep path: claim a slot, accumulate every step, extract.
function _acquire_one_multistep!(plan, results, prns, result_idx, samples,
        intermediate_frequency_hz, sampling_frequency_hz, chip_rate_hz, code_length, code_period,
        num_doppler_bins, doppler_step, subsample_interpolation, store_power_bins)
    prn = @inbounds prns[result_idx]
    prn_idx = findfirst(==(prn), plan.prns)
    scratch, slot = _claim_scratch!(plan)
    try
        accumulator = scratch.noncoherent_accumulator
        fill!(accumulator, 0f0)
        for pass_idx in 1:plan.num_doppler_passes,
            step_idx in 1:plan.num_noncoherent_integrations
            _accumulate_prn_step_tiled!(accumulator,
                _signal_block_ffts_for_step(plan, step_idx, pass_idx),
                plan, scratch, prn, step_idx - 1, pass_idx)
        end
        results[result_idx] = _extract_result!(plan, scratch, prn, prn_idx, accumulator,
            samples, intermediate_frequency_hz,
            sampling_frequency_hz, chip_rate_hz, code_length, code_period,
            num_doppler_bins, doppler_step, subsample_interpolation, store_power_bins)
    finally
        _release_scratch!(plan, slot)
    end
    return nothing
end

# Sequential path (N_nc == 1): per PRN, power cells stream straight into the result
# statistics (see `_acquire_prn_streamed!`).
function _acquire_sequential!(plan, samples, prns, segment_length, intermediate_frequency_hz,
                               sampling_frequency_hz, subsample_interpolation, store_power_bins,
                               results_channel)
    _fill_signal_block_ffts!(plan, samples, segment_length, intermediate_frequency_hz, sampling_frequency_hz)

    results = resize!(plan.acq_results_buf, length(prns))
    chip_rate_hz = ustrip(Hz, get_chip_rate(plan.signal))
    code_length = get_code_length(plan.signal)
    code_period = get_code_period(plan.signal)
    num_doppler_bins = length(plan.doppler_bins)
    doppler_step = step(plan.doppler_bins)

    _foreach_prn_chunk(plan, eachindex(prns), results, results_channel) do result_idx
        _acquire_one_sequential!(plan, results, prns, result_idx, samples,
            intermediate_frequency_hz, sampling_frequency_hz, chip_rate_hz, code_length,
            code_period, num_doppler_bins, doppler_step,
            subsample_interpolation, store_power_bins)
    end
    return results
end

# One PRN of the sequential path.
function _acquire_one_sequential!(plan, results, prns, result_idx, samples,
        intermediate_frequency_hz, sampling_frequency_hz, chip_rate_hz, code_length, code_period,
        num_doppler_bins, doppler_step, subsample_interpolation, store_power_bins)
    prn = @inbounds prns[result_idx]
    prn_idx = findfirst(==(prn), plan.prns)
    scratch, slot = _claim_scratch!(plan)
    try
        store_buf = store_power_bins ? _get_result_buffer!(plan, prn_idx) : nothing

        peak_power, peak_doppler_bin, peak_col =
            _acquire_prn_streamed!(plan, scratch, prn, store_buf)

        results[result_idx] = _extract_result_streamed!(plan, scratch, prn,
            peak_power, peak_doppler_bin, peak_col, store_buf,
            samples, intermediate_frequency_hz,
            sampling_frequency_hz, chip_rate_hz, code_length, code_period,
            num_doppler_bins, doppler_step, subsample_interpolation)
    finally
        _release_scratch!(plan, slot)
    end
    return nothing
end

# The per-PRN (num_doppler_bins × num_code_phase_bins) `store_power_bins` buffer,
# allocated on first use; the only full surface on the sequential path.
function _get_result_buffer!(plan::AcquisitionPlan, prn_idx::Int)
    cached = plan.result_buffers[prn_idx]
    buf = cached === nothing ?
        Matrix{Float32}(undef, length(plan.doppler_bins), plan.num_code_phase_bins) :
        cached
    plan.result_buffers[prn_idx] = buf
    return buf
end

# Streamed per-PRN pipeline of the sequential path: build each coherent tile,
# transform it to the Doppler domain and reduce every power cell on the fly into
# the global peak, per-row sums (OppositeRow noise) and, if the estimator needs
# them, per-column sums (GlobalMean). Cells are stored only into `store_buf`.
#
# Ties go to the first maximum in (Doppler pass, column block, code phase in the
# block, rotation, sorted Doppler row) order (see `_fold_tile_peaks`).
#
# Returns `(peak_power, peak_doppler_bin, peak_col)`: sorted-Doppler row and
# effective cp-axis column (including the rotation-slice offset).
function _acquire_prn_streamed!(
    plan::AcquisitionPlan,
    scratch,
    prn::Int,
    store_buf::Union{Nothing,Matrix{Float32}},
)
    pass_fft_bins = plan.pass_fft_bins
    block_size = plan.block_size
    samples_per_code = plan.samples_per_code
    simple_path = _simple_path_active(plan)
    num_slices = _num_search_slices(plan)
    row_sums = scratch.row_sums_buf
    fill!(row_sums, 0f0)
    col_sums = scratch.col_sums_buf
    collect_col_sums = !isempty(col_sums)
    collect_col_sums && fill!(col_sums, 0f0)
    prn_conj_fft = plan.prn_conj_ffts[prn]
    col_max = scratch.col_max_buf
    col_max_row = scratch.col_max_row_buf
    # Sign-search inputs depend only on the PRN, not on the Doppler pass.
    patterns = simple_path ? _EMPTY_SIGN_PATTERNS : plan.sign_patterns_by_prn[prn]

    peak_power = -Inf32
    peak_doppler_bin = 1
    peak_col = 1

    # Each Doppler pass covers the full code-phase range and fills its own rows of
    # the stitched grid.
    for pass_idx in 1:plan.num_doppler_passes
        signal_block_ffts = _signal_block_ffts_for_step(plan, 1, pass_idx)
        rows = _pass_rows(plan, pass_idx)
        block_idx_offset = (pass_idx - 1) * plan.num_blocks
        for col_block_idx in 0:plan.num_blocks-1
            col_offset = col_block_idx * block_size
            tile_t = _build_search_tile_t!(scratch, signal_block_ffts, prn_conj_fft,
                col_block_idx, plan, simple_path)
            for slice_idx in 0:num_slices-1
                power = _slice_power_tile!(scratch, tile_t, patterns, slice_idx,
                    col_block_idx, plan, simple_path)
                _stream_power_tile_t!(row_sums, col_sums, collect_col_sums, store_buf,
                    power, col_offset + slice_idx * samples_per_code, pass_fft_bins,
                    rows, col_max, col_max_row, slice_idx + 1)
            end
            peak_power, peak_doppler_bin, peak_col = _fold_tile_peaks(
                col_max, col_max_row, col_offset, samples_per_code,
                peak_power, peak_doppler_bin, peak_col)
            _maybe_yield_block(plan, block_idx_offset + col_block_idx)
        end
    end
    return peak_power, peak_doppler_bin, peak_col
end

# Reduce one Doppler-domain transposed tile `(block_size, pass_fft_bins)` in raw
# FFT-bin order, complex (`_build_doppler_tile_t!`) or power
# (`_sign_search_tile_power!`), into sorted (fftshifted) Doppler row sums, optional
# column sums and stored power at cp columns `dest_col_offset .+ (1:block_size)`.
# Only the pass's kept `rows` are reduced (see `PassRows`); `col_sums` accumulates
# across passes (zeroed once per PRN by the caller). Per-column maxima and their
# stitched rows go to column `slice` of `col_max`/`col_max_row` for
# `_fold_tile_peaks`, indexed in place because a column view costs SIMD throughput.
function _stream_power_tile_t!(
    row_sums::Vector{Float32},
    col_sums::Vector{Float32},
    collect_col_sums::Bool,
    store_buf::Union{Nothing,Matrix{Float32}},
    tile_t::AbstractMatrix{<:Union{ComplexF32,Float32}},
    dest_col_offset::Int,
    pass_fft_bins::Int,
    rows::PassRows,
    col_max::Matrix{Float32},
    col_max_row::Matrix{Int},
    slice::Int,
)
    block_size = size(tile_t, 1)
    shift = pass_fft_bins ÷ 2
    front = pass_fft_bins - shift
    @inbounds for c in 1:block_size
        col_max[c, slice] = -Inf32
        col_max_row[c, slice] = 1
    end
    @inbounds for i in 1:rows.num_rows
        r = _raw_doppler_bin(rows.src_offset + i, shift, front)
        dst = rows.dest_offset + i
        row_sum = 0f0
        @simd for c in 1:block_size
            v = _cell_power(tile_t[c, r])
            row_sum += v
            better = v > col_max[c, slice]
            col_max[c, slice] = ifelse(better, v, col_max[c, slice])
            col_max_row[c, slice] = ifelse(better, dst, col_max_row[c, slice])
        end
        row_sums[dst] += row_sum
        if collect_col_sums
            @simd for c in 1:block_size
                col_sums[dest_col_offset + c] += _cell_power(tile_t[c, r])
            end
        end
        if store_buf !== nothing
            for c in 1:block_size
                store_buf[dst, dest_col_offset + c] = _cell_power(tile_t[c, r])
            end
        end
    end
    return nothing
end

# Fold one tile's per-column maxima `col_max[c, s]` / `col_max_row[c, s]` (local
# code phase `c`, rotation slice `s`) into the running peak; a tie goes to the
# lowest code phase, then the lowest rotation.
function _fold_tile_peaks(
    col_max::Matrix{Float32},
    col_max_row::Matrix{Int},
    col_offset::Int,
    samples_per_code::Int,
    peak_power::Float32,
    peak_doppler_bin::Int,
    peak_col::Int,
)
    block_size, num_slices = size(col_max)
    # Per slice, a 1-D scan for the first maximum above the running peak (~2× faster
    # than a nested code-phase-major loop); across slices the larger value, then the
    # lower code phase, wins. Same result as one code-phase-major scan.
    best_power = peak_power
    best_row = peak_doppler_bin
    best_c = 0
    best_s = 0
    @inbounds for s in 1:num_slices
        base = (s - 1) * block_size
        slice_power = peak_power
        slice_row = 1
        slice_c = 0
        for c in 1:block_size
            if col_max[base + c] > slice_power
                slice_power = col_max[base + c]
                slice_row = col_max_row[base + c]
                slice_c = c
            end
        end
        slice_c == 0 && continue
        if slice_power > best_power || (slice_power == best_power && slice_c < best_c)
            best_power = slice_power
            best_row = slice_row
            best_c = slice_c
            best_s = s
        end
    end
    best_c == 0 && return peak_power, peak_doppler_bin, peak_col
    return best_power, best_row, col_offset + (best_s - 1) * samples_per_code + best_c
end

# Recompute power column `global_col` (effective cp axis) of Doppler pass `pass_idx`
# into `dest`, in that pass's sorted-Doppler order (all `pass_fft_bins` rows; see
# `_doppler_row_to_pass`), for subsample interpolation without `store_power_bins`.
# Rebuilds one tile (~1/block_size of a pass) with the same transform as the
# streamed pass, so the cells are bit-identical to those the peak search saw.
function _recompute_column_power!(
    dest::Vector{Float32},
    plan::AcquisitionPlan,
    scratch,
    prn::Int,
    global_col::Int,
    pass_idx::Int,
)
    signal_block_ffts = _signal_block_ffts_for_step(plan, 1, pass_idx)
    samples_per_code = plan.samples_per_code
    block_size = plan.block_size
    cp_col0 = (global_col - 1) % samples_per_code       # 0-based cp column
    rotation_idx = (global_col - 1) ÷ samples_per_code
    col_block_idx = cp_col0 ÷ block_size
    local_col = cp_col0 % block_size + 1
    simple_path = _simple_path_active(plan)
    tile_t = _build_search_tile_t!(scratch, signal_block_ffts,
        plan.prn_conj_ffts[prn], col_block_idx, plan, simple_path)
    patterns = simple_path ? _EMPTY_SIGN_PATTERNS : plan.sign_patterns_by_prn[prn]
    power = _slice_power_tile!(scratch, tile_t, patterns, rotation_idx,
        col_block_idx, plan, simple_path)
    _gather_power_column!(dest, power, local_col)
    return dest
end

# Power of code phase `local_col` of a Doppler-domain transposed tile (raw bin
# order) into `dest` in sorted-Doppler row order.
function _gather_power_column!(dest::Vector{Float32},
        tile_t::AbstractMatrix{<:Union{ComplexF32,Float32}}, local_col::Int)
    num_doppler_bins = length(dest)
    shift = num_doppler_bins ÷ 2
    front = num_doppler_bins - shift
    @inbounds for dst in 1:num_doppler_bins
        dest[dst] = _cell_power(tile_t[local_col, _raw_doppler_bin(dst, shift, front)])
    end
    return dest
end

# Exact secondary-code phase estimate. The FM-DBZP rotation index (`rotation_block`)
# is off by ±1 at worst-case code phases, where chip and sub-chip code phase entangle.
# Instead, at the peak's `(doppler, code_phase)`, despread the first `L =
# num_secondary_rotations` per-period prompt correlations against each of the `L`
# secondary-code rotations and take the strongest: a full secondary-code period is
# unambiguous (bounded periodic autocorrelation), so this is exact at every code
# phase. Using only the first `L` periods keeps an unknown bit flip (N > L) out; the
# NH phase is constant across bits anyway (N is a multiple of L).
#
# Carrier wipe-off uses a phasor reset each period (one `sincos` per period), bounding
# Float32 drift to one primary-code period. Where `gen_code` bakes in the secondary
# code (e.g. GPS L5I) the reference carries one constant chip, a global ±1 that
# cancels in the magnitude `argmax`.
function _estimate_secondary_code_phase(plan, prn, samples, intermediate_frequency_hz,
                                        sampling_frequency_hz, code_phase, doppler_hz)
    signal = plan.signal
    L = plan.num_secondary_rotations
    spc = plan.samples_per_code
    sec = get_secondary_code(signal)
    code = gen_code(spc, signal, prn, plan.sampling_frequency, get_chip_rate(signal), code_phase)
    phase_step = -2.0 * π * (intermediate_frequency_hz + doppler_hz) / sampling_frequency_hz
    dphi = ComplexF32(cos(phase_step), sin(phase_step))
    zs = Vector{ComplexF32}(undef, L)
    @inbounds for k in 0:L-1
        base = k * spc
        s0, c0 = sincos(phase_step * base)
        carr = ComplexF32(c0, s0)
        acc = zero(ComplexF32)
        for n in 0:spc-1
            acc += ComplexF32(samples[base + n + 1]) * carr * ComplexF32(code[n + 1])
            carr *= dphi
        end
        zs[k + 1] = acc
    end
    best_r = 0
    best_mag = -1.0f0
    @inbounds for r in 0:L-1
        s = zero(ComplexF32)
        for k in 0:L-1
            s += Float32(get_secondary_code_chip(sec, prn, mod(k + r, L))) * zs[k + 1]
        end
        mag = abs2(s)
        if mag > best_mag
            best_mag = mag
            best_r = r
        end
    end
    return best_r
end

# Whether a peak clears the CFAR test of `is_detected` at its default pfa, gating
# the secondary-code phase estimator: a non-detected PRN would only despread noise,
# so its phase stays `nothing` and absent PRNs in a wide search pay nothing.
#
# The cell count INCLUDES the rotation expansion (`num_doppler_bins ×
# samples_per_code × num_secondary_rotations`, as `get_num_cells`); without it the
# threshold drops enough for noise peaks to fire the estimator on absent PRNs
# (the AcquireSignals/L5I regression; same undercount fixed in #70).
function _passes_secondary_phase_gate(plan, num_doppler_bins, peak_to_noise)
    num_cells = num_doppler_bins * plan.samples_per_code * plan.num_secondary_rotations
    threshold = _cfar_threshold(0.01, num_cells, plan.num_noncoherent_integrations,
        plan.sign_search_null)
    return peak_to_noise > threshold
end

# Read the peak out of `power_bins` and assemble an AcquisitionResults (multistep
# path). `power_bins` is the slot's accumulator, reused by the next PRN, so the
# `store_power_bins` copy must happen here.
function _extract_result!(plan, scratch, prn, prn_idx, power_bins, samples, intermediate_frequency_hz,
                          sampling_frequency_hz, chip_rate_hz, code_length, code_period,
                          num_doppler_bins, doppler_step, subsample_interpolation, store_power_bins)
    col_sums_buf = scratch.col_sums_buf

    signal_power, noise_power, code_bin_idx, doppler_bin_idx = est_signal_noise_power(
        power_bins,
        sampling_frequency_hz,
        chip_rate_hz,
        col_sums_buf,
        plan.noise_estimator,
    )

    peak_to_noise = (signal_power + noise_power) / noise_power
    # The peak SNR after coherent integration over `T` is `(C/N₀)·T`, so dividing
    # by `T` gives C/N₀ in Hz, independent of the search configuration. `T` is the
    # *coherent* integration time (N code periods), the span `signal_power` was
    # accumulated over; one code period would overstate C/N₀ by `10·log₁₀(N)` dB.
    # Noncoherent accumulation needs no term: it scales signal and noise means
    # alike. The result is a lower bound: real coherent gain is `(C/N₀)·T·L` with
    # loss `L ≤ 1` (residual in-bin frequency error, phase noise, bit transitions),
    # conservative for a detection or quality gate.
    coherent_integration_time = plan.num_coherently_integrated_code_periods * code_period
    cn0 = dBHz(signal_power / noise_power / coherent_integration_time)

    # On the rotation path the cp axis is `samples_per_code * num_secondary_rotations`
    # long and a column encodes `(cp_within, rotation_idx)`. Only `cp_within` is used;
    # the secondary-code phase comes from `_estimate_secondary_code_phase`.
    samples_per_code = plan.samples_per_code
    rotation_block = (code_bin_idx - 1) ÷ samples_per_code
    scrambled_col = (code_bin_idx - 1) % samples_per_code
    delay_samples = _fmdbzp_column_to_tau(scrambled_col, plan.num_blocks, plan.block_size)
    code_phase = mod(-delay_samples * chip_rate_hz / sampling_frequency_hz, code_length)

    if subsample_interpolation
        # Neighbours stay within the SAME rotation block: other blocks are other
        # secondary-code hypotheses, not adjacent code phases.
        num_code_bins = samples_per_code
        col_left  = mod(scrambled_col - 1, num_code_bins) + rotation_block * samples_per_code
        col_right = mod(scrambled_col + 1, num_code_bins) + rotation_block * samples_per_code
        power_left  = power_bins[doppler_bin_idx, col_left + 1]
        power_peak  = power_bins[doppler_bin_idx, code_bin_idx]
        power_right = power_bins[doppler_bin_idx, col_right + 1]
        if max(power_left, power_right) > sqrt(noise_power)
            fractional_col_offset = _parabolic_interp(power_left, power_peak, power_right)
            delay_samples_interp = delay_samples + fractional_col_offset
            code_phase = mod(-delay_samples_interp * chip_rate_hz / sampling_frequency_hz, code_length)
        end
    end

    doppler = plan.doppler_bins[doppler_bin_idx]
    dop_row_left, dop_row_right = _doppler_neighbour_rows(plan, doppler_bin_idx)
    # A peak on the edge row of a stitched grid has no outer neighbour: no Doppler
    # interpolation.
    if subsample_interpolation && dop_row_left != 0 && dop_row_right != 0
        dop_left  = power_bins[dop_row_left, code_bin_idx]
        dop_peak  = power_bins[doppler_bin_idx, code_bin_idx]
        dop_right = power_bins[dop_row_right, code_bin_idx]
        if max(dop_left, dop_right) > sqrt(noise_power)
            fractional_doppler_offset = _parabolic_interp(dop_left, dop_peak, dop_right)
            doppler = doppler + fractional_doppler_offset * doppler_step
        end
    end

    # Rotation path only, and only for a detected peak (`_passes_secondary_phase_gate`).
    secondary_code_phase = if plan.num_secondary_rotations > 1
        if _passes_secondary_phase_gate(plan, num_doppler_bins, peak_to_noise)
            _estimate_secondary_code_phase(plan, prn, samples, intermediate_frequency_hz,
                sampling_frequency_hz, code_phase, ustrip(Hz, doppler))
        else
            nothing
        end
    else
        nothing
    end

    result_buf = if store_power_bins
        copyto!(_get_result_buffer!(plan, prn_idx), power_bins)
    else
        nothing
    end

    return AcquisitionResults(
        plan.signal,
        prn,
        plan.sampling_frequency,
        doppler,
        code_phase,
        secondary_code_phase,
        cn0,
        Float32(noise_power),
        Float32(peak_to_noise),
        plan.num_noncoherent_integrations,
        result_buf,
        plan.doppler_bins,
        plan.num_blocks,
        plan.block_size,
        plan.num_secondary_rotations,
        plan.sign_search_null,
    )
end

# Sequential-path counterpart of `_extract_result!`, built from the statistics of
# `_acquire_prn_streamed!` without a power surface. Peak-neighbour cells for
# subsample interpolation come from `store_buf` if present, else are recomputed for
# the up-to-three columns involved (`_recompute_column_power!`).
function _extract_result_streamed!(plan, scratch, prn,
                                   peak_power, peak_doppler_bin, peak_col,
                                   store_buf, samples, intermediate_frequency_hz,
                                   sampling_frequency_hz, chip_rate_hz, code_length, code_period,
                                   num_doppler_bins, doppler_step, subsample_interpolation)
    num_cp_cols = plan.num_code_phase_bins
    noise_power = if plan.noise_estimator isa GlobalMeanNoiseEstimator
        samples_per_chip = floor(Int, sampling_frequency_hz / chip_rate_hz)
        _global_mean_from_colsums(scratch.col_sums_buf, num_doppler_bins,
            peak_col, samples_per_chip)
    else
        # OppositeRow: mean of the row half the grid away from the peak, noise-only
        # by construction (see `est_signal_noise_power`).
        opp_row = mod(peak_doppler_bin - 1 + num_doppler_bins ÷ 2, num_doppler_bins) + 1
        scratch.row_sums_buf[opp_row] / Float32(num_cp_cols)
    end
    signal_power = peak_power - noise_power

    peak_to_noise = (signal_power + noise_power) / noise_power
    # Coherent integration time: see `_extract_result!`.
    coherent_integration_time = plan.num_coherently_integrated_code_periods * code_period
    cn0 = dBHz(signal_power / noise_power / coherent_integration_time)

    # Column layout: see `_extract_result!`.
    samples_per_code = plan.samples_per_code
    rotation_block = (peak_col - 1) ÷ samples_per_code
    scrambled_col = (peak_col - 1) % samples_per_code
    delay_samples = _fmdbzp_column_to_tau(scrambled_col, plan.num_blocks, plan.block_size)
    code_phase = mod(-delay_samples * chip_rate_hz / sampling_frequency_hz, code_length)

    doppler = plan.doppler_bins[peak_doppler_bin]

    if subsample_interpolation
        # Same rotation block and Doppler edge-row rules as `_extract_result!`.
        num_code_bins = samples_per_code
        col_left  = mod(scrambled_col - 1, num_code_bins) + rotation_block * samples_per_code
        col_right = mod(scrambled_col + 1, num_code_bins) + rotation_block * samples_per_code
        dop_row_left, dop_row_right = _doppler_neighbour_rows(plan, peak_doppler_bin)
        interpolate_doppler = dop_row_left != 0 && dop_row_right != 0
        local power_left::Float32, power_right::Float32
        dop_left = dop_right = 0f0
        if store_buf !== nothing
            power_left  = store_buf[peak_doppler_bin, col_left + 1]
            power_right = store_buf[peak_doppler_bin, col_right + 1]
            if interpolate_doppler
                dop_left  = store_buf[dop_row_left, peak_col]
                dop_right = store_buf[dop_row_right, peak_col]
            end
        else
            # Read each neighbour from its own pass: an edge row's Doppler
            # neighbour lives in the adjacent pass.
            col_power = scratch.col_power_buf
            peak_pass, peak_pass_row = _doppler_row_to_pass(plan, peak_doppler_bin)
            if interpolate_doppler
                left_pass, left_pass_row = _doppler_row_to_pass(plan, dop_row_left)
                right_pass, right_pass_row = _doppler_row_to_pass(plan, dop_row_right)
                _recompute_column_power!(col_power, plan, scratch, prn, peak_col, left_pass)
                dop_left = col_power[left_pass_row]
                right_pass == left_pass ||
                    _recompute_column_power!(col_power, plan, scratch, prn, peak_col, right_pass)
                dop_right = col_power[right_pass_row]
            end
            power_left  = _recompute_column_power!(col_power, plan, scratch, prn,
                col_left + 1, peak_pass)[peak_pass_row]
            power_right = _recompute_column_power!(col_power, plan, scratch, prn,
                col_right + 1, peak_pass)[peak_pass_row]
        end
        if max(power_left, power_right) > sqrt(noise_power)
            fractional_col_offset = _parabolic_interp(power_left, peak_power, power_right)
            delay_samples_interp = delay_samples + fractional_col_offset
            code_phase = mod(-delay_samples_interp * chip_rate_hz / sampling_frequency_hz, code_length)
        end
        if interpolate_doppler && max(dop_left, dop_right) > sqrt(noise_power)
            fractional_doppler_offset = _parabolic_interp(dop_left, peak_power, dop_right)
            doppler = doppler + fractional_doppler_offset * doppler_step
        end
    end

    # As in `_extract_result!`.
    secondary_code_phase = if plan.num_secondary_rotations > 1
        if _passes_secondary_phase_gate(plan, num_doppler_bins, peak_to_noise)
            _estimate_secondary_code_phase(plan, prn, samples, intermediate_frequency_hz,
                sampling_frequency_hz, code_phase, ustrip(Hz, doppler))
        else
            nothing
        end
    else
        nothing
    end

    return AcquisitionResults(
        plan.signal,
        prn,
        plan.sampling_frequency,
        doppler,
        code_phase,
        secondary_code_phase,
        cn0,
        Float32(noise_power),
        Float32(peak_to_noise),
        plan.num_noncoherent_integrations,
        store_buf,
        plan.doppler_bins,
        plan.num_blocks,
        plan.block_size,
        plan.num_secondary_rotations,
        plan.sign_search_null,
    )
end

"""
    acquire!(plan::AcquisitionPlan, samples, prn::Integer; kwargs...) -> AcquisitionResults

Single-PRN method of [`acquire!`](@ref); returns one [`AcquisitionResults`](@ref).
"""
function acquire!(
    plan::AcquisitionPlan,
    samples,
    prn::Integer;
    intermediate_frequency = 0.0Hz,
    subsample_interpolation::Bool = false,
    store_power_bins::Bool = false,
)
    only(acquire!(plan, samples, [prn]; intermediate_frequency, subsample_interpolation,
        store_power_bins))
end

"""
    acquire(signal, samples, sampling_frequency, prns; kwargs...) -> Vector{AcquisitionResults}

Convenience wrapper: calls [`plan_acquire`](@ref) then [`acquire!`](@ref).

# Arguments

  - `signal`: GNSS signal (e.g. `GPSL1CA()`)
  - `samples`: Complex baseband signal samples
  - `sampling_frequency`: Sampling frequency
  - `prns`: PRN numbers to search

# Keyword Arguments forwarded to `plan_acquire`

See [`plan_acquire`](@ref) for details.

  - `min_doppler_coverage`: Minimum one-sided Doppler coverage (default: `7000Hz`)
  - `num_coherently_integrated_code_periods`: Code periods per coherent block (default: `1`)
  - `bit_edge_search_steps`: Bit edge search positions (default: `1`)
  - `num_noncoherent_integrations`: Non-coherent integration steps (default: `1`)
  - `use_secondary_code`: Secondary-code rotation search (default: `true`)
  - `max_secondary_code_rotations`: Cap on the rotation-search size (default: `32`)
  - `fft_flag`: Accepted for compatibility and ignored (default: `FFTL.MEASURE`)
  - `max_doppler_passes`: Maximum number of Doppler passes (default: `nothing`,
    automatic)

# Keyword Arguments forwarded to `acquire!`

See [`acquire!`](@ref) for details.

  - `intermediate_frequency`: Intermediate frequency (default: `0.0Hz`)
  - `subsample_interpolation`: Parabolic interpolation (default: `false`)
  - `store_power_bins`: Keep the power surface in each result (default: `false`)

# Returns

`Vector{AcquisitionResults}`, one per PRN; [`acquire_stream`](@ref) streams them.

# See also

[`acquire_stream`](@ref), [`plan_acquire`](@ref), [`acquire!`](@ref)
"""
function acquire(
    signal::AbstractGNSSSignal,
    samples,
    sampling_frequency,
    prns::AbstractVector{<:Integer};
    intermediate_frequency = 0.0Hz,
    min_doppler_coverage = 7000Hz,
    num_coherently_integrated_code_periods::Int = 1,
    bit_edge_search_steps::Int = 1,
    num_noncoherent_integrations::Int = 1,
    use_secondary_code::Bool = true,
    max_secondary_code_rotations::Int = 32,
    fft_flag = FFTL.MEASURE,
    max_doppler_passes::Union{Int,Nothing} = nothing,
    subsample_interpolation::Bool = false,
    store_power_bins::Bool = false,
)
    plan = plan_acquire(
        signal,
        sampling_frequency,
        collect(Int, prns);
        min_doppler_coverage,
        num_coherently_integrated_code_periods,
        bit_edge_search_steps,
        num_noncoherent_integrations,
        use_secondary_code,
        max_secondary_code_rotations,
        fft_flag,
        max_doppler_passes,
    )
    acquire!(plan, samples, collect(Int, prns); intermediate_frequency, subsample_interpolation,
        store_power_bins)
end

"""
    acquire_stream(signal, samples, sampling_frequency, prns; kwargs...) -> Channel{AcquisitionResults}

Convenience wrapper: calls [`plan_acquire`](@ref) then [`acquire_stream!`](@ref).

```julia
for result in acquire_stream(signal, samples, sampling_frequency, 1:32; intermediate_frequency)
    is_detected(result) && start_tracking(result)
end
```

Takes the keyword arguments of [`acquire`](@ref) (same defaults) plus `buffer_size`
(default: `length(prns)`, see [`acquire_stream!`](@ref)).

Planning happens before the channel is returned. When acquiring repeatedly, hoist the
plan out with [`plan_acquire`](@ref) and use [`acquire_stream!`](@ref).

# See also

[`acquire_stream!`](@ref), [`acquire`](@ref), [`plan_acquire`](@ref)
"""
function acquire_stream(
    signal::AbstractGNSSSignal,
    samples,
    sampling_frequency,
    prns::AbstractVector{<:Integer};
    intermediate_frequency = 0.0Hz,
    min_doppler_coverage = 7000Hz,
    num_coherently_integrated_code_periods::Int = 1,
    bit_edge_search_steps::Int = 1,
    num_noncoherent_integrations::Int = 1,
    use_secondary_code::Bool = true,
    max_secondary_code_rotations::Int = 32,
    fft_flag = FFTL.MEASURE,
    max_doppler_passes::Union{Int,Nothing} = nothing,
    subsample_interpolation::Bool = false,
    store_power_bins::Bool = false,
    buffer_size::Int = length(prns),
)
    plan = plan_acquire(
        signal,
        sampling_frequency,
        collect(Int, prns);
        min_doppler_coverage,
        num_coherently_integrated_code_periods,
        bit_edge_search_steps,
        num_noncoherent_integrations,
        use_secondary_code,
        max_secondary_code_rotations,
        fft_flag,
        max_doppler_passes,
    )
    acquire_stream!(plan, samples, collect(Int, prns); intermediate_frequency,
        subsample_interpolation, store_power_bins, buffer_size)
end

"""
    acquire_stream(f::Function, signal, samples, sampling_frequency, prns; kwargs...)

Scoped form of [`acquire_stream`](@ref): runs `f(results)` and stops the search when
`f` returns, however it returns.

```julia
acquire_stream(signal, samples, sampling_frequency, 1:32; intermediate_frequency) do results
    for result in results
        is_detected(result) && break
    end
end
```

Prefer this whenever the consumer may stop early (see [`acquire_stream!`](@ref)).
Returns whatever `f` returns.

# See also

[`acquire_stream`](@ref), [`acquire_stream!`](@ref)
"""
function acquire_stream(
    f::Function,
    signal::AbstractGNSSSignal,
    samples,
    sampling_frequency,
    prns::AbstractVector{<:Integer};
    intermediate_frequency = 0.0Hz,
    min_doppler_coverage = 7000Hz,
    num_coherently_integrated_code_periods::Int = 1,
    bit_edge_search_steps::Int = 1,
    num_noncoherent_integrations::Int = 1,
    use_secondary_code::Bool = true,
    max_secondary_code_rotations::Int = 32,
    fft_flag = FFTL.MEASURE,
    max_doppler_passes::Union{Int,Nothing} = nothing,
    subsample_interpolation::Bool = false,
    store_power_bins::Bool = false,
    buffer_size::Int = length(prns),
)
    plan = plan_acquire(
        signal,
        sampling_frequency,
        collect(Int, prns);
        min_doppler_coverage,
        num_coherently_integrated_code_periods,
        bit_edge_search_steps,
        num_noncoherent_integrations,
        use_secondary_code,
        max_secondary_code_rotations,
        fft_flag,
        max_doppler_passes,
    )
    acquire_stream!(f, plan, samples, collect(Int, prns); intermediate_frequency,
        subsample_interpolation, store_power_bins, buffer_size)
end

"""
    acquire(signal, samples, sampling_frequency, prn::Integer; kwargs...) -> AcquisitionResults

Single-PRN method of [`acquire`](@ref); returns one [`AcquisitionResults`](@ref).
"""
function acquire(
    signal::AbstractGNSSSignal,
    samples,
    sampling_frequency,
    prn::Integer;
    kwargs...,
)
    only(acquire(signal, samples, sampling_frequency, [prn]; kwargs...))
end

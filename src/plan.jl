# src/plan.jl

# Per-thread scratch buffers, one per pool slot, built in `plan_acquire`. Internal.
#
# The pipeline is tiled: the coherent surface is built one `(pass_fft_bins,
# block_size)` column-block tile at a time per Doppler pass (`_build_coherent_tile!`)
# and reduced immediately. The full `(num_doppler_bins, num_code_phase_bins)` power
# surface exists only as one `noncoherent_accumulator` per slot when
# `num_noncoherent_integrations > 1`, and in the per-PRN `result_buffers` when
# `store_power_bins = true`.
struct AcquisitionScratch{P2,P3,P4}
    # This slot's own FFT plans. FFTL plans own their work buffers, so a plan must
    # not be applied by two tasks at once: per-PRN kernels take their plans from the
    # claimed slot, never from the shared `AcquisitionPlan`. (FFTL shares twiddles
    # between plans of one size, so the per-slot copies are cheap.)
    double_block_bfft_plan::P2                      # in-place backward FFT (unnormalised), size fft_size
    col_fft_plan::P3                                # per-column Doppler FFT (sign-search kernels)
    doppler_fft_plan::P4                            # Doppler FFT along dim 2 of `coherent_tile_t`
    double_block_buf::Vector{ComplexF32}            # length fft_size (padded 2*block_size)
    corr_buf::Vector{ComplexF32}                    # length fft_size (padded 2*block_size)
    # One column-block tile of the coherent surface, (pass_fft_bins, block_size).
    # Every consumer is column-oriented, so the full (pass_fft_bins,
    # samples_per_code) matrix is never built.
    coherent_tile::Matrix{ComplexF32}
    # Same memory as `coherent_tile`, reshaped to the transposed (block_size,
    # pass_fft_bins) layout the production kernels use (`_build_coherent_tile_t!`).
    # Only the full-matrix test references use `coherent_tile`.
    coherent_tile_t::Matrix{ComplexF32}
    # Running per-code-phase max / argmax (sorted Doppler row) over one transposed
    # tile for the streamed peak search, (block_size, num_secondary_rotations): one
    # column per rotation, folded code-phase-major by `_fold_tile_peaks`.
    col_max_buf::Matrix{Float32}
    col_max_row_buf::Matrix{Int}
    col_buf::Vector{ComplexF32}                     # length pass_fft_bins
    # N_nc > 1 power accumulator, (num_doppler_bins, num_code_phase_bins) over the
    # stitched Doppler grid. The multistep loop is PRN-outer (a slot carries one PRN
    # through all accumulation steps), so there are `min(nthreads, num_cores,
    # num_prns)` surfaces, not one per PRN. 0×0 at N_nc == 1.
    noncoherent_accumulator::Matrix{Float32}
    # N_nc == 1: running per-row (sorted-Doppler) power sums for the OppositeRow
    # noise estimate, length num_doppler_bins. Length 0 on the multistep path.
    row_sums_buf::Vector{Float32}
    # Single-column power (length pass_fft_bins) for the streamed path's on-demand
    # column recompute during subsample interpolation.
    col_power_buf::Vector{Float32}
    # Sign search (`_sign_search_tile_power!`: secondary-code rotations, bit
    # polarities, bit-edge alignments); all 0-sized on the simple path.
    # Sign-modulated, Doppler-transformed copy of `coherent_tile_t`, (block_size,
    # pass_fft_bins); the tile itself is reused by every hypothesis.
    modulated_tile::Matrix{ComplexF32}
    # Power max-reduced over a rotation's hypotheses, (block_size, pass_fft_bins).
    # Only when a rotation has several hypotheses; else `modulated_tile` is reduced
    # directly.
    hypothesis_power::Matrix{Float32}
    # Per-row hypothesis signs for the tile's two code-phase ranges, (pass_fft_bins, 2).
    row_signs::Matrix{Float32}
    # One Doppler-transformed tile per bit segment, (block_size, pass_fft_bins) each,
    # for alignments combined by Gray code (`_direct_hypotheses`), else empty; and the
    # running segment signs of that enumeration.
    segment_tiles::Vector{Matrix{ComplexF32}}
    segment_signs::Vector{Float32}
    # Per-column power sums, length num_code_phase_bins when consumed (multistep
    # extraction via `est_signal_noise_power`, or GlobalMean on the streamed path).
    # Length 0 at N_nc == 1 with the default OppositeRow estimator.
    col_sums_buf::Vector{Float32}
    # Multistep path: per-row code-drift shifts, refilled per accumulation step and
    # Doppler pass and folded into the per-column destination scatter; one per kept
    # bin (`doppler_bins_per_pass`). Length 0 at N_nc == 1 (step 0 never drifts).
    code_drift_shifts::Vector{Int}
end

"""
    AcquisitionPlan

Pre-computed acquisition plan for FM-DBZP (Heckler & Garrison 2009).

See [`plan_acquire`](@ref) and [`acquire`](@ref).
"""
struct AcquisitionPlan{S<:AbstractGNSSSignal,DS,P1,P2,P3,P4,R,E<:AbstractNoiseEstimator}
    signal::S
    sampling_frequency::typeof(1.0Hz)
    samples_per_code::Int       # paper N_τ  — samples per code period
    # Code-phase columns of the noncoherent buffer / result: `samples_per_code *
    # num_secondary_rotations` with the rotation search, so each rotation gets its own
    # columns instead of a cell-wise max; else `samples_per_code`. A peak column decodes
    # as `(cp_within, rotation_idx) = ((col-1) % samples_per_code + 1, (col-1) ÷ samples_per_code)`.
    num_code_phase_bins::Int
    num_blocks::Int             # paper N_step — blocks per code period (power of 2)
    block_size::Int             # paper B_size — samples per block = samples_per_code ÷ num_blocks
    num_coherently_integrated_code_periods::Int       # paper N     — total code periods per coherent integration
    num_bits::Int          # paper N_db  — bit periods per coherent block (1 for pilot/sub-bit)
    bit_edge_search_steps::Int          # paper N_be  — bit edge search positions (1 = disabled)
    num_noncoherent_integrations::Int
    # prn_conj_ffts[prn] is (fft_size, num_blocks); column k+1 = conj(FFT(PRN
    # sub-block k zero-padded to fft_size)), conjugated here, not in the inner loop.
    prn_conj_ffts::Dict{Int,Matrix{ComplexF32}}
    # In-place forward FFT, size fft_size. Only fills `signal_block_ffts` on the
    # calling task; the plans the per-PRN kernels apply live in each scratch slot
    # (P2–P4, see `AcquisitionScratch`).
    double_block_fft_plan::P1
    # Searched Doppler grid: `num_doppler_passes * doppler_bins_per_pass` Hz values at
    # multiples of the bin spacing from `-(n÷2)·spacing` (fftshifted order). Result
    # rows index into it.
    doppler_bins::DS
    # Doppler passes (issue #101, see src/doppler_passes.jl). The range is
    # searched by `num_doppler_passes` FM-DBZP passes of `pass_fft_bins`
    # (= num_coh * num_blocks) bins each. Pass `k` runs on the signal
    # downconverted by an extra `doppler_pass_offsets_hz[k]` and contributes its
    # `doppler_bins_per_pass` central bins — sorted rows
    # `pass_row_offset+1 : pass_row_offset+doppler_bins_per_pass` of its own
    # grid — to rows `(k-1)*doppler_bins_per_pass+1 : k*doppler_bins_per_pass`
    # of `doppler_bins`. One pass with `doppler_bins_per_pass ==
    # pass_fft_bins` is the classic single-grid search.
    num_doppler_passes::Int
    doppler_bins_per_pass::Int
    pass_fft_bins::Int
    pass_row_offset::Int
    doppler_pass_offsets_hz::Vector{Float64}
    # Delay per code period in samples, shared across PRNs within each pass.
    # All zeros when the requested code drift is below the tolerance.
    code_doppler_shifts_per_period::Vector{Float64}
    # Positive-frequency phase ramps per pass, excluding period zero. Nothing
    # for inactive passes; conjugate symmetry halves the coefficient storage.
    code_doppler_phasors::Vector{Union{Nothing,Matrix{ComplexF32}}}
    # Signal-block FFT cache, (fft_size, num_coh*num_blocks*N_nc*num_doppler_passes):
    # FFT(signal double-block k) for every accumulation segment and pass (pass-major,
    # see `_signal_block_ffts_for_step`). Filled serially once per `acquire!`, then
    # read-only across the PRN loop. Caching all segments (16 bytes per signal sample
    # per pass) lets the multistep loop run PRN-outer with `min(nthreads, num_cores,
    # num_prns)` accumulators and no recompute.
    signal_block_ffts::Matrix{ComplexF32}
    # Downconverted segment (length segment_length), filled once per accumulation
    # step before the per-PRN loop, so one instance serves all threads.
    downconverted_samples::Vector{ComplexF32}
    fftshift_perm::Vector{Int}               # length pass_fft_bins — fftshift row permutation
    # Per PRN: a copy of power_bins when `acquire!` gets `store_power_bins = true`;
    # `nothing` until the first such call, then reused in place.
    result_buffers::Vector{Union{Nothing,Matrix{Float32}}}
    prns::Vector{Int}
    # Scratch pool of `min(nthreads, num_cores, num_prns)` slots. A chunk task claims
    # a free slot per PRN (`scratch_free` / `scratch_lock`) instead of indexing by
    # `Threads.threadid()`, which would need one slot per thread `acquire!` ever ran
    # on and grow over a long (24/7) session (Issue #60). All slots are built up
    # front, so the construction footprint is the steady-state footprint. Slots are
    # tile-sized (nothing scales with `samples_per_code`), plus one
    # `noncoherent_accumulator` each at N_nc > 1. Slot 1 doubles as the ambient
    # single-threaded scratch (`_default_scratch`).
    thread_scratch::Vector{AcquisitionScratch{P2,P3,P4}}
    scratch_free::Vector{Int}        # indices of currently-free slots in `thread_scratch`
    scratch_lock::Threads.SpinLock   # guards `scratch_free`
    # One search per plan at a time (`_claim_plan!`): `acquire!` holds this for its
    # duration, `acquire_stream!` until its search task finishes, possibly long after
    # the call returned. A second search throws `PlanInUseError` instead of writing
    # the same buffers from two tasks.
    in_use::Threads.Atomic{Bool}
    # Cooperative cancellation for `acquire_stream!`: set when a consumer stops
    # early, checked between PRNs (`_run_prn_chunk`), reset by `_claim_plan!`. Lives
    # on the plan because a plan hosts one search at a time.
    cancelled::Threads.Atomic{Bool}
    # The per-PRN kernels `yield()` every `preempt_block_stride` code blocks, bounding
    # how long a chunk task holds a thread against a co-resident soft-real-time task
    # (Issue #89); `0` (default) disables it. Set once from `max_blocking_time` by
    # `_calibrate_preempt_stride!`, which needs the finished plan, hence the `Ref`.
    preempt_block_stride::Base.RefValue{Int}
    # Concrete-typed to avoid boxing allocations.
    acq_results_buf::Vector{R}
    # Noise-power estimator used by `est_signal_noise_power`.
    noise_estimator::E
    # Secondary-code rotation search configuration.
    use_secondary_code::Bool
    max_secondary_code_rotations::Int
    # Rotation phases to enumerate: the secondary-code length when the search is
    # active, else 1.
    num_secondary_rotations::Int
    # ±1 secondary-code pattern per rotation, (num_coh_periods,
    # num_secondary_rotations) per PRN (one all-+1 column without a rotation search),
    # for `_sign_search_tile_power!`, which adds the bit signs. Empty on the simple
    # path. PRN-independent patterns share one matrix under every PRN key.
    sign_patterns_by_prn::Dict{Int,Matrix{Float32}}
    # CFAR null distribution of a cell that is the max over several sign
    # hypotheses (bit polarities × bit-edge alignments, per rotation);
    # `nothing` when each cell is one hypothesis. See `SignSearchNull`.
    sign_search_null::Union{SignSearchNull,Nothing}
end

"""
    PlanInUseError <: Exception

Thrown when a search is started on an [`AcquisitionPlan`](@ref) that is still serving
an earlier one. A plan owns the buffers the search writes into, so exactly one search
may use it at a time.

The usual cause is a stream that was abandoned without being shut down — `break`ing out
of `for result in acquire_stream!(...)` leaves the search running, because a `for` loop
does not close the channel it iterates. Use the `do`-block form of
[`acquire_stream!`](@ref), which shuts the search down however the block is left.
Not exported: write `Acquisition.PlanInUseError`.
"""
struct PlanInUseError <: Exception end

function Base.showerror(io::IO, ::PlanInUseError)
    print(io, """
        PlanInUseError: this AcquisitionPlan is still in use by an earlier search.

        A plan owns the buffers a search writes into, so only one search may use it at
        a time. If you stopped consuming an `acquire_stream!` early — a `break` out of
        `for result in acquire_stream!(...)`, say — the search is still running: a
        `for` loop does not close the channel it iterates. The `do`-block form shuts
        the search down however the block is left:

            acquire_stream!(plan, signal, prns) do results
                for result in results
                    is_detected(result) && break
                end
            end
        """)
end

# Take exclusive ownership of the plan for one search (see `in_use`) and clear the
# cancellation flag left by a cancelled stream.
function _claim_plan!(plan::AcquisitionPlan)
    Threads.atomic_cas!(plan.in_use, false, true) === false || throw(PlanInUseError())
    plan.cancelled[] = false
    return nothing
end

_release_plan!(plan::AcquisitionPlan) = (plan.in_use[] = false; nothing)

# Number of odd prime factors (with multiplicity) of `n` when `n` is of the form
# 2^a·3^b·5^c·7^d, else `typemax(Int)`.
function _num_odd_small_factors(n::Int)
    k = 0
    for p in (3, 5, 7)
        while n % p == 0
            n ÷= p
            k += 1
        end
    end
    n == 1 << trailing_zeros(n) || return typemax(Int)
    return k
end

"""
    _inner_fft_size(double_block_size) -> Int

Length the inner double-block correlation FFT is zero-padded to: the smallest
`n >= double_block_size` of the form `2^a` times at most two factors from
`{3, 5, 7}` (e.g. 250 → 256, 1250 → 1280, 2046 → 2048, 6250 → 6272).

`block_size` follows from the sampling frequency and can carry awkward prime factors
(16.368 MHz → 2046 = 2·3·11·31; 5 MHz → 1250 = 2·5⁴), while FFTL is fastest on
power-of-two-heavy lengths. Over 2·block_size in 128–13000, this rule is within
~0.5% (geometric mean, worst 1.18×) of the fastest 7-smooth length up to +35% found
by exhaustive timing; the next 7-smooth size is 24% slower on average and up to
2.1× slower (radix-5 chains such as 1250 = 2·5⁴ and 6250 = 2·5⁵).
"""
function _inner_fft_size(double_block_size::Int)
    n = double_block_size
    while _num_odd_small_factors(n) > 2
        n += 1
    end
    return n
end

# Slot 1 is the ambient single-threaded scratch, used by `acquire!` before the
# per-PRN loop (downconversion, signal-block FFTs) and by test/REPL code that drives
# the kernels directly.
_default_scratch(plan::AcquisitionPlan) = plan.thread_scratch[1]

"""
    get_num_samples(plan::AcquisitionPlan) -> Int

The number of samples a search with `plan` reads: `num_noncoherent_integrations`
coherent windows of `num_coherently_integrated_code_periods` code periods each. Pass
[`acquire!`](@ref) at least this many; size a sample buffer from it.
"""
get_num_samples(plan::AcquisitionPlan) = plan.num_noncoherent_integrations *
    plan.num_coherently_integrated_code_periods * plan.samples_per_code

# Claim an exclusive scratch slot. Returns `(scratch, slot)`; the caller MUST return
# the slot via `_release_scratch!` (try/finally).
#
# `_claim_plan!` allows one search per plan and the PRN loop spawns at most one
# chunk per slot, so the free list is never empty. The retry loop is a guard that
# waits rather than allocating beyond the pool if a caller ever drives the kernels
# outside `acquire!`; it yields rather than spins, so it does not starve the chunk
# about to release a slot.
@inline function _claim_scratch!(plan::AcquisitionPlan)
    idx = 0
    while true
        lock(plan.scratch_lock)
        if !isempty(plan.scratch_free)
            idx = pop!(plan.scratch_free)
            unlock(plan.scratch_lock)
            break
        end
        unlock(plan.scratch_lock)
        yield()  # only reached under unsupported concurrent use of one plan
    end
    return (@inbounds plan.thread_scratch[idx]), idx
end

@inline function _release_scratch!(plan::AcquisitionPlan, idx::Int)
    lock(plan.scratch_lock)
    push!(plan.scratch_free, idx)
    unlock(plan.scratch_lock)
    return nothing
end

"""
    _precompute_prn_ffts!(prn_ffts, signal, prn, sampling_frequency, samples_per_code, num_blocks, block_size, fft_size, fft_plan)

Populate `prn_ffts[prn]` with a `(fft_size, num_blocks)` matrix whose column `k+1`
holds `conj(FFT([code[k*block_size+1:(k+1)*block_size] ; zeros(fft_size-block_size)]))`:
PRN sub-block `k` zero-padded to `fft_size` (`>= 2*block_size`, see `_inner_fft_size`).

## Algorithm

Coherent-matrix cell `[row_k, col_block_r]` correlates signal double-block `k` with
PRN sub-block `(k + r) mod num_blocks` (Prasad 2009, Steps 3 & 5). Across the column
blocks the sub-blocks tile the whole code, giving the full `samples_per_code`
correlation gain rather than the `block_size` gain of a single sub-block.
"""
function _precompute_prn_ffts!(
    prn_conj_ffts::Dict{Int,Matrix{ComplexF32}},
    signal,
    prn::Int,
    sampling_frequency,
    samples_per_code::Int,
    num_blocks::Int,
    block_size::Int,
    fft_size::Int,
    fft_plan,
)
    prn_code = gen_code(samples_per_code, signal, prn, sampling_frequency, get_chip_rate(signal), 0.0)
    conj_fft_matrix = zeros(ComplexF32, fft_size, num_blocks)
    fft_buf = zeros(ComplexF32, fft_size)
    for block_idx in 0:num_blocks-1
        fft_buf .= 0
        fft_buf[1:block_size] .= ComplexF32.(prn_code[block_idx*block_size+1:(block_idx+1)*block_size])
        mul!(fft_buf, fft_plan, fft_buf)
        @. conj_fft_matrix[:, block_idx+1] = conj(fft_buf)
    end
    prn_conj_ffts[prn] = conj_fft_matrix
end

# Number of full bit periods in the coherent window (paper N_db), validating the
# window and `bit_edge_search_steps` against `code_periods_per_bit` (0 for a pilot:
# no bits, no edge). A window of at most one bit holds one bit with at most one
# transition, searched at `bit_edge_search_steps` evenly spaced code-period
# boundaries (`_edge_alignment`), so the step count must divide the window. A longer
# window must span whole bits for a consistent FM-DBZP sub-block structure, and the
# step count must divide the bit period. Returns an `ArgumentError` for a window that
# breaks a rule.
function _num_bits(signal, code_periods_per_bit, num_coherently_integrated_code_periods,
                   bit_edge_search_steps)
    if code_periods_per_bit == 0
        bit_edge_search_steps == 1 || return ArgumentError(
            "bit_edge_search_steps must be 1 for $(typeof(signal).name.name), a pilot, which broadcasts no bits, " *
            "got $bit_edge_search_steps.")
        return 1
    end
    if num_coherently_integrated_code_periods < code_periods_per_bit
        num_coherently_integrated_code_periods % bit_edge_search_steps == 0 || return ArgumentError(
            "bit_edge_search_steps=$bit_edge_search_steps must divide " *
            "num_coherently_integrated_code_periods=$num_coherently_integrated_code_periods " *
            "when the window is shorter than a bit (code_periods_per_bit=$code_periods_per_bit).")
        return 1
    end
    num_coherently_integrated_code_periods % code_periods_per_bit == 0 || return ArgumentError(
        "num_coherently_integrated_code_periods=$num_coherently_integrated_code_periods must be divisible by " *
        "code_periods_per_bit=$code_periods_per_bit (code periods per bit).")
    code_periods_per_bit % bit_edge_search_steps == 0 || return ArgumentError(
        "bit_edge_search_steps=$bit_edge_search_steps must divide code_periods_per_bit=$code_periods_per_bit.")
    num_coherently_integrated_code_periods ÷ code_periods_per_bit
end

# The coherent-length rules of `plan_acquire`, shared with
# `get_num_coherently_integrated_code_periods`.
# Returns the secondary-code length and `num_bits` (paper N_db), or an `ArgumentError`
# naming the rule a window breaks, for the caller to throw or to skip the window.
function _check_coherent_length(signal, prns, num_coherently_integrated_code_periods,
                                bit_edge_search_steps, use_secondary_code,
                                max_secondary_code_rotations)
    num_coherently_integrated_code_periods >= 1 || return ArgumentError("num_coherently_integrated_code_periods must be >= 1")
    bit_edge_search_steps >= 1 || return ArgumentError("bit_edge_search_steps must be >= 1, got $bit_edge_search_steps")
    if num_coherently_integrated_code_periods == 1 && bit_edge_search_steps > 1
        return ArgumentError("bit_edge_search_steps must be 1 when num_coherently_integrated_code_periods == 1 (sub-bit mode; no bit boundary search applies), got $bit_edge_search_steps")
    end

    # Secondary-code length per satellite (BeiDou B1I/B3I GEO satellites carry no NH20,
    # length 1). One plan searches one set of rotations, so the PRNs must agree on it
    # whenever the rotation search runs.
    secondary_code_lengths = isempty(prns) ? [get_secondary_code_length(signal)] :
                             sort!(unique(get_secondary_code_length(signal, prn) for prn in prns))
    if use_secondary_code && num_coherently_integrated_code_periods > 1 &&
       length(secondary_code_lengths) > 1
        return ArgumentError(
            "The PRNs have secondary codes of $(join(secondary_code_lengths, " and ")) chips " *
            "(get_secondary_code_length(signal, prn); BeiDou GEO satellites carry no NH20 " *
            "overlay), so one secondary-code rotation search cannot cover them. Plan the GEO " *
            "PRNs separately (plan_acquire_groups does), set " *
            "num_coherently_integrated_code_periods = 1, or set use_secondary_code = false.")
    end
    # Mixed lengths only get here with the rotation search off.
    secondary_code_length = first(secondary_code_lengths)

    # Rotation search cap, checked before any heavy allocation so large-L signals
    # (e.g. GPS L1C-P, L=1800) fail fast.
    let L = secondary_code_length
        if use_secondary_code && L > 1 && num_coherently_integrated_code_periods > 1 && L > max_secondary_code_rotations
            return ArgumentError(
                "Secondary-code rotation search size exceeds the per-plan cap for " *
                "$(typeof(signal).name.name): " *
                "get_secondary_code_length(signal, prn)=$L > max_secondary_code_rotations=$max_secondary_code_rotations " *
                "at num_coherently_integrated_code_periods=$num_coherently_integrated_code_periods. " *
                "Remedies (in order): " *
                "(1) reduce num_coherently_integrated_code_periods; " *
                "(2) raise max_secondary_code_rotations to at least $L; or " *
                "(3) set use_secondary_code = false to opt out of the rotation search.")
        end
        # With the rotation search active, N must be a whole multiple of L:
        #
        #  - N > L, non-multiple: the trailing partial period has no clean cyclic
        #    rotation.
        #  - Any non-multiple, notably N < L (e.g. 5 ms on GPS L5I, NH10): ±Doppler sign
        #    ambiguity (issue #68). Over a partial period a wrong rotation fits a
        #    frequency-mirrored carrier almost as well as the true rotation fits the
        #    true one, so a near-equal mirror peak at -f flips the Doppler sign at
        #    random under noise and tracking is seeded ~2|f| off. Only a full period
        #    (N % L == 0) bounds the secondary code's periodic autocorrelation.
        #
        # For data signals this mostly coincides with the code_periods_per_bit check
        # below, but also catches the sub-bit regime that check allows.
        if use_secondary_code && L > 1 &&
           num_coherently_integrated_code_periods > 1 &&
           num_coherently_integrated_code_periods % L != 0
            return ArgumentError(
                "Secondary-code rotation search requires num_coherently_integrated_code_periods " *
                "to be a whole multiple of the secondary-code length L=$L, got " *
                "num_coherently_integrated_code_periods=$num_coherently_integrated_code_periods. " *
                "A partial secondary-code period makes the rotation search produce a ±Doppler " *
                "sign ambiguity — a near-equal mirror peak at -f whose sign flips at random under " *
                "noise (issue #68). Remedies (in order): " *
                "(1) set num_coherently_integrated_code_periods to a multiple of $L " *
                "(e.g. $L for one full secondary-code period); " *
                "(2) set num_coherently_integrated_code_periods = 1 and raise " *
                "num_noncoherent_integrations for a robust sign at coarser Doppler resolution; or " *
                "(3) set use_secondary_code = false to opt out of the rotation search.")
        end
    end

    # num_bits (paper N_db), validated per satellite's bit period: BeiDou B1I/B3I GEO
    # satellites broadcast D2 bits ten times shorter than D1, and one plan holds one
    # num_bits, so the PRNs must agree. Agreement is checked first, so a window only
    # some bit periods reject reports the PRN mix.
    code_periods_per_bit_by_prn = isempty(prns) ? [get_code_periods_per_bit(signal)] :
                                     sort!(unique(get_code_periods_per_bit(signal, prn) for prn in prns))
    if length(code_periods_per_bit_by_prn) > 1
        num_bits_by_period = map(code_periods_per_bit_by_prn) do code_periods_per_bit
            num_bits = _num_bits(signal, code_periods_per_bit,
                num_coherently_integrated_code_periods, bit_edge_search_steps)
            num_bits isa ArgumentError ? nothing : num_bits
        end
        allequal(num_bits_by_period) || return ArgumentError(
            "The PRNs span $(join(code_periods_per_bit_by_prn, " and ")) code periods per bit " *
            "(get_code_periods_per_bit(signal, prn); BeiDou GEO satellites broadcast D2 " *
            "bits ten times shorter than D1), so " *
            "num_coherently_integrated_code_periods=$num_coherently_integrated_code_periods " *
            "does not span the same whole number of bits on each. Plan the GEO PRNs " *
            "separately (plan_acquire_groups does), or set " *
            "num_coherently_integrated_code_periods <= $(minimum(code_periods_per_bit_by_prn)).")
    end
    num_bits = _num_bits(signal, first(code_periods_per_bit_by_prn),
        num_coherently_integrated_code_periods, bit_edge_search_steps)
    num_bits isa ArgumentError && return num_bits
    return (; secondary_code_length, num_bits)
end

"""
    plan_acquire(signal, sampling_frequency, prns; kwargs...) -> AcquisitionPlan

Pre-compute an FM-DBZP acquisition plan: buffers, FFT plans, conjugated PRN FFTs,
and the compiled plan-dependent kernels. Compilation is per plan *shape* (sampling
frequency, coherent and non-coherent lengths, Doppler grid, search path), so the
first plan of a shape the package image does not cover takes one to two seconds
longer. The first [`acquire!`](@ref) still compiles the sample-type-dependent part
(~0.4 s); see [Avoiding first-call latency](@ref) to move all of it into your own
package's precompilation.

The plan can be passed to [`acquire!`](@ref) repeatedly without re-allocating. The
per-thread scratch pool is sized to `min(Threads.nthreads(), num_cores)` at call
time, so start Julia with `-t N` first for multi-threaded acquisition. Scratch
buffers are tile-sized, so extra threads cost little memory.

# Arguments

- `signal`: GNSS signal (e.g. `GPSL1CA()`)
- `sampling_frequency`: Sampling frequency
- `prns`: PRN numbers to pre-compute (e.g. `1:32`). On BeiDou B1I and B3I, a
  coherent window longer than two code periods spans a different number of bits
  on a GEO satellite (D2, 500 bit/s) than on the others (D1, 50 bit/s), so
  plan the GEO PRNs separately there, e.g. with [`plan_acquire_groups`](@ref). An
  empty `prns` gives a plan that searches nothing, checked against the signal's own bit
  period and secondary-code length.

# Keyword Arguments

- `min_doppler_coverage`: Minimum guaranteed one-sided Doppler reach
  (default: `7000Hz`). Both ends of the searched grid will be at least
  `±min_doppler_coverage`. Controls `num_blocks` — see
  [Algorithm Constraints and Trade-offs](@ref) for details.
- `num_coherently_integrated_code_periods`: Number of code periods per coherent
  integration block (default: `1`). Determines Doppler resolution:
  `bin_spacing = 1 / (num_coherently_integrated_code_periods × T_code)`.
  [`get_num_coherently_integrated_code_periods`](@ref) finds the shortest accepted
  length for a bin spacing.
- `bit_edge_search_steps`: Number of bit-edge alignment candidates to search
  (default: `1`, disabled). Only valid for data signals and
  `num_coherently_integrated_code_periods > 1`. When the window holds at most
  one bit (`num_coherently_integrated_code_periods ≤ get_code_periods_per_bit(signal)`),
  it searches for one bit transition at `bit_edge_search_steps − 1` evenly
  spaced code-period boundaries, plus the no-transition hypothesis, and must
  divide `min(num_coherently_integrated_code_periods, get_code_periods_per_bit(signal))`. For
  longer windows it places the first bit edge at `bit_edge_search_steps` evenly
  spaced positions within a bit period, must divide `get_code_periods_per_bit(signal)`, and
  searches every sign of the partial bits at both ends and the whole bits in
  between.
- `num_noncoherent_integrations`: Number of successive non-coherent integration
  steps (default: `1`). The samples passed to `acquire!` must contain at least
  `num_noncoherent_integrations` full segments, [`get_num_samples`](@ref) in all.
- `use_secondary_code`: enable the secondary-code rotation search (default: `true`).
  When the PRNs carry a secondary code of length
  `L = get_secondary_code_length(signal, prn) > 1` and
  `num_coherently_integrated_code_periods > 1`, the search jointly estimates the
  unknown secondary-code start phase, recovering the full coherent gain.
  **`num_coherently_integrated_code_periods` must then be a whole multiple of `L`**
  (e.g. `10` for GPS L5I's NH10); a partial period causes a ±Doppler sign ambiguity
  (a mirror peak at `-f`; issue #68) and is rejected. `L` is per PRN: BeiDou B1I/B3I
  GEO satellites carry no NH20 (`L = 1`), and PRNs of different `L` cannot share one
  rotation search, so plan the GEO PRNs separately ([`plan_acquire_groups`](@ref)).
  `false` opts out (no constraint, less gain when a secondary code is present).
- `max_secondary_code_rotations`: cap on the secondary-code rotation-search size
  (default: `32`). `plan_acquire` errors if the PRNs' `L` exceeds this, before
  allocating buffers, so large-`L` signals (e.g. GPS L1C-P, `L = 1800`) fail fast.
- `noise_estimator`: noise-power estimator for the CFAR test statistic. Defaults to
  [`OppositeRowNoiseEstimator`](@ref), which averages one Doppler row and is robust
  to Doppler-conditional banding (DC offset, IF spurs, narrowband interferers);
  recommended for real IF signals. [`GlobalMeanNoiseEstimator`](@ref) has lower
  variance when the noise floor is i.i.d. across the grid, as in synthetic-AWGN
  tests. See [Detecting Satellites](@ref) for the rationale.
- `fft_flag`: FFT planning flag, accepted for compatibility and ignored — FFTL
  plans do not measure (default: `FFTL.MEASURE`).
- `max_doppler_passes`: largest number of narrow Doppler passes the search may
  be split into (default: `nothing`, automatic, no fixed cap). When
  `samples_per_code` has sparse divisors, the smallest `num_blocks` reaching
  `min_doppler_coverage` in one grid can be far too large (1.542 MHz needs 257 for
  ±7 kHz). `plan_acquire` then covers the range in several passes with a small
  `num_blocks`, each downconverted to its own centre, stitched into one uniform
  grid — only when a cost model expects it to be clearly cheaper, and keeping every
  searched Doppler within a single ideal grid's edge loss; see
  [Doppler Passes](@ref). Passes are also used when code Doppler would drift more
  than 0.1 chip within a coherent window: each pass compensates its centre's drift
  once per code period, and narrower passes keep the residual within 0.1 chip when
  the cap permits. `1` always uses the uncompensated single grid.
- `tune`: measure alternative Doppler layouts on this machine during planning
  (default: `false`). Up to two other layouts shortlisted by cost are timed against
  the model's choice with warmed, complete `acquire!` searches (signal preparation
  and the requested PRN batch); a challenger must beat the measured minimum by more
  than 5%. Planning takes longer and temporarily holds candidate plans; the chosen
  layout is then fixed. See [Measured Layout Selection](@ref).
- `tuning_prns`: PRN batch used for measurements (default: `prns`). Must be a
  nonempty subset of the planned PRNs. For a plan reused for single-PRN searches,
  pass e.g. `tune = true, tuning_prns = [1]` while planning all required PRNs.
- `tuning_intermediate_frequency`: Intermediate frequency used in measurements (default:
  `0.0Hz`). Tuning uses reproducible synthetic `ComplexF32` noise and the plan's
  search settings; match this and `tuning_prns` to the intended workload, since a
  different sample type or workload can have a different optimum.
- `max_blocking_time`: upper bound on how long the per-PRN work may hold a
  thread without yielding to the Julia scheduler (default: `nothing`, unbounded).
  Pass a time quantity, e.g. `max_blocking_time = 100u"µs"`.

  Julia's scheduler is cooperative, so a co-resident soft-real-time task (a
  tracking loop feeding a hardware correlator) otherwise waits for a whole chunk of
  PRNs. With this set, the per-PRN kernels `yield()` every few code blocks.
  `plan_acquire` times one PRN pass to convert the time into a block stride, so the
  setting means the same across sampling rates, Doppler grids and machines.

  Measured on a 1 kHz tracking loop (1 ms epoch) running alongside a continuous
  32-PRN GPS L1 C/A `acquire!` at 2.048 MHz, 8 threads, 6 × 2000 epochs — p99
  wake lateness of the tracking loop and acquisitions per second:

  | `max_blocking_time` | p99 lateness | throughput |
  |---|---|---|
  | `nothing` (default) | 0.753 ms | 845/s |
  | `270µs` (one PRN)   | 0.218 ms | 878/s |
  | `70µs`              | 0.078 ms | 895/s |
  | `35µs`              | 0.040 ms | 881/s |
  | `8µs` (one block)   | 0.009 ms | 755/s |

  The p99 tracks the requested bound closely but is an estimate, not a guarantee
  (see `_calibrate_preempt_stride!`). Each yield costs ~250 ns: down to roughly an
  eighth of a PRN pass the throughput cost is within run-to-run noise; only the
  one-block extreme is visibly expensive (a solo `acquire!` goes from 1.016 ms to
  1.250 ms). Results are bit-identical with or without the setting.

# See also

[`acquire!`](@ref), [`acquire`](@ref)
"""
function plan_acquire(
    signal::AbstractGNSSSignal,
    sampling_frequency,
    prns::AbstractVector{<:Integer};
    tune::Bool = false,
    tuning_prns::AbstractVector{<:Integer} = prns,
    tuning_intermediate_frequency = 0.0Hz,
    max_blocking_time = nothing,
    kwargs...,
)
    if tune
        isempty(tuning_prns) && throw(ArgumentError("tuning_prns must not be empty"))
        all(prn -> prn in prns, tuning_prns) || throw(ArgumentError(
            "tuning_prns must be a subset of the planned PRNs"))
        isfinite(ustrip(Hz, tuning_intermediate_frequency)) || throw(ArgumentError(
            "tuning_intermediate_frequency must be finite"))
    end
    plan = _plan_acquire(signal, sampling_frequency, prns;
        max_blocking_time = max_blocking_time, kwargs...)
    if tune
        build(layout) = _plan_acquire(signal, sampling_frequency, prns;
            max_blocking_time = max_blocking_time, _doppler_layout = layout, kwargs...)
        plan = _tune_acquisition_plan(plan, tuning_prns, tuning_intermediate_frequency, build;
            min_doppler_coverage = get(kwargs, :min_doppler_coverage, 7000Hz),
            max_doppler_passes = get(kwargs, :max_doppler_passes, nothing))
    end
    return plan
end

"""
    get_num_coherently_integrated_code_periods(signal, prns;
        max_doppler_bin_spacing = nothing, bit_edge_search_steps = 1,
        use_secondary_code = true, max_secondary_code_rotations = 32) -> Union{Int,Nothing}

The shortest `num_coherently_integrated_code_periods` that [`plan_acquire`](@ref)
accepts for `signal` and `prns` with these settings and whose Doppler bin spacing,
`1 / (num_coherently_integrated_code_periods × T_code)`, is at most
`max_doppler_bin_spacing`; `nothing` if no length is accepted. Without
`max_doppler_bin_spacing` it is the shortest accepted length at all, usually `1`. As in
`plan_acquire`, an empty `prns` stands for the signal's own bit period and
secondary-code length, which on BeiDou B1I/B3I are those of the non-GEO satellites.

Rounding up to an accepted length only makes the bin spacing finer: 30 Hz on GPS L1 C/A
needs 34 code periods and gives 40, two whole bits; 100 Hz on GPS L5Q gives 20, one
whole NH20 period. `nothing` means the rotation search is ruled out but the spacing
needs more than one code period: the PRNs' secondary code is longer than
`max_secondary_code_rotations` (GPS L1C-P) or they disagree on it (BeiDou GEO PRNs next
to the others; see [`plan_acquire_groups`](@ref)).

```julia
num_coherently_integrated_code_periods = get_num_coherently_integrated_code_periods(
    GPSL5I(), 1:32; max_doppler_bin_spacing = 100Hz)  # 10, one NH10 period
```
"""
function get_num_coherently_integrated_code_periods(
    signal::AbstractGNSSSignal,
    prns::AbstractVector{<:Integer};
    max_doppler_bin_spacing = nothing,
    bit_edge_search_steps::Int = 1,
    use_secondary_code::Bool = true,
    max_secondary_code_rotations::Int = 32,
)
    shortest = if isnothing(max_doppler_bin_spacing)
        1
    else
        ustrip(Hz, max_doppler_bin_spacing) > 0 || throw(ArgumentError(
            "max_doppler_bin_spacing must be positive, got $max_doppler_bin_spacing"))
        # The tolerance keeps a spacing that is an exact divisor, e.g. 50 Hz on a 1 ms
        # code, from rounding up past it.
        max(1, ceil(Int, upreferred(1 / (max_doppler_bin_spacing * get_code_period(signal))) - 1e-9))
    end
    # Beyond the longest bit period the rules only ask for multiples of the bit and
    # secondary-code periods and of bit_edge_search_steps, so one of their common
    # multiples on from there is accepted if any length is.
    periods = isempty(prns) ?
        [get_code_periods_per_bit(signal), get_secondary_code_length(signal)] :
        [f(signal, prn) for prn in prns for f in (get_code_periods_per_bit, get_secondary_code_length)]
    longest = max(shortest, maximum(periods)) + lcm(filter(!iszero, periods)..., bit_edge_search_steps)
    for num_coherently_integrated_code_periods in shortest:longest
        checked = _check_coherent_length(signal, prns, num_coherently_integrated_code_periods,
            bit_edge_search_steps, use_secondary_code, max_secondary_code_rotations)
        checked isa ArgumentError || return num_coherently_integrated_code_periods
    end
    return nothing
end

"""
    plan_acquire_groups(signal, sampling_frequency, prns; max_doppler_bin_spacing = nothing,
        kwargs...) -> Tuple

Plan `prns` in as few plans as [`plan_acquire`](@ref) allows, each with the shortest
coherent window [`get_num_coherently_integrated_code_periods`](@ref) finds for
`max_doppler_bin_spacing`. PRNs that differ in bit period
(`get_code_periods_per_bit(signal, prn)`) or secondary-code length
(`get_secondary_code_length(signal, prn)`), as BeiDou B1I/B3I GEO satellites (D2 bits,
no NH20) do from the others, are planned apart when the window spans more than one code
period: each group then gets the window its bits allow. Otherwise, as at a bin spacing of
1 kHz or more on a 1 ms code, all PRNs share one plan. The plans come as a tuple, in the
order of each group's first PRN; plans of different window lengths differ in type. No
PRNs give no plans, `()`.

The other keywords go to every `plan_acquire` call; `bit_edge_search_steps`,
`use_secondary_code` and `max_secondary_code_rotations` also to
`get_num_coherently_integrated_code_periods`. The window comes from
`max_doppler_bin_spacing` alone: passing `num_coherently_integrated_code_periods` throws an
`ArgumentError`, and a fixed window is planned with `plan_acquire`. Throws an
`ArgumentError` too if a group has no accepted window length.

The plans' windows can differ in length, so they read different numbers of samples. One
buffer serves them all if it holds `maximum(get_num_samples, plans)`
([`get_num_samples`](@ref)); `acquire!` reads from its start:

```julia
plans = plan_acquire_groups(BeiDouB1I(), 5e6Hz, 1:63; max_doppler_bin_spacing = 300Hz)
num_samples = maximum(get_num_samples, plans)  # the non-GEO plan's 20 ms, not the GEO plan's 4 ms
results = reduce(vcat, [acquire!(plan, samples, plan.prns) for plan in plans])
```
"""
function plan_acquire_groups(
    signal::AbstractGNSSSignal,
    sampling_frequency,
    prns::AbstractVector{<:Integer};
    max_doppler_bin_spacing = nothing,
    bit_edge_search_steps::Int = 1,
    use_secondary_code::Bool = true,
    max_secondary_code_rotations::Int = 32,
    kwargs...,
)
    haskey(kwargs, :num_coherently_integrated_code_periods) && throw(ArgumentError(
        "plan_acquire_groups chooses the coherent window from max_doppler_bin_spacing and " *
        "takes no num_coherently_integrated_code_periods. Plan a fixed window with " *
        "plan_acquire."))
    group_key(prn) = (get_code_periods_per_bit(signal, prn), get_secondary_code_length(signal, prn))
    groups = [filter(prn -> group_key(prn) == key, prns) for key in unique(map(group_key, prns))]
    group_num_periods = map(groups) do group
        num_coherently_integrated_code_periods = get_num_coherently_integrated_code_periods(
            signal, group; max_doppler_bin_spacing, bit_edge_search_steps,
            use_secondary_code, max_secondary_code_rotations)
        isnothing(num_coherently_integrated_code_periods) && throw(ArgumentError(
            "No coherent window plan_acquire accepts meets " *
            "max_doppler_bin_spacing=$max_doppler_bin_spacing for PRNs $group of " *
            "$(typeof(signal).name.name) (secondary code of " *
            "$(get_secondary_code_length(signal, first(group))) chips, " *
            "max_secondary_code_rotations=$max_secondary_code_rotations). Raise " *
            "max_doppler_bin_spacing, raise max_secondary_code_rotations, or set " *
            "use_secondary_code = false."))
        num_coherently_integrated_code_periods
    end
    # The groups share one plan when they agree on the window and plan_acquire accepts it
    # for all PRNs at once, as at one code period, where bit and secondary-code periods
    # do not matter. Merging only at the groups' own window keeps each as short as it can be.
    if length(groups) > 1 && allequal(group_num_periods) &&
       !(_check_coherent_length(signal, prns, first(group_num_periods), bit_edge_search_steps,
            use_secondary_code, max_secondary_code_rotations) isa ArgumentError)
        groups, group_num_periods = [collect(prns)], group_num_periods[1:1]
    end
    plans = map(groups, group_num_periods) do group, num_coherently_integrated_code_periods
        plan_acquire(signal, sampling_frequency, group;
            num_coherently_integrated_code_periods, bit_edge_search_steps,
            use_secondary_code, max_secondary_code_rotations, kwargs...)
    end
    return Tuple(plans)
end

function _plan_acquire(
    signal::AbstractGNSSSignal,
    sampling_frequency,
    prns::AbstractVector{<:Integer};
    min_doppler_coverage = 7000Hz,
    num_coherently_integrated_code_periods::Int = 1,
    bit_edge_search_steps::Int = 1,
    num_noncoherent_integrations::Int = 1,
    noise_estimator::AbstractNoiseEstimator = OppositeRowNoiseEstimator(),
    use_secondary_code::Bool = true,
    max_secondary_code_rotations::Int = 32,
    fft_flag = FFTL.MEASURE,
    max_blocking_time = nothing,
    max_doppler_passes::Union{Int,Nothing} = nothing,
    _doppler_layout = nothing,
)
    num_noncoherent_integrations >= 1 || throw(ArgumentError("num_noncoherent_integrations must be >= 1, got $num_noncoherent_integrations"))
    checked = _check_coherent_length(signal, prns, num_coherently_integrated_code_periods,
        bit_edge_search_steps, use_secondary_code, max_secondary_code_rotations)
    checked isa ArgumentError && throw(checked)
    (; secondary_code_length, num_bits) = checked

    samples_per_code = ceil(Int, get_code_period(signal) * sampling_frequency)

    # Blocks per code period and Doppler passes (src/doppler_passes.jl).
    #
    # Single grid: the smallest divisor of samples_per_code whose grid
    # `range(-(n÷2)·spacing, step=spacing, length=n)` covers ±min_doppler_coverage
    # at both ends:
    #
    #   coverage = num_blocks * bin_width                (bin_width = fs / samples_per_code)
    #   spacing  = coverage / (N_coh * num_blocks) = bin_width / N_coh
    #   highest searched value >= coverage/2 - spacing >= min_doppler_coverage
    #   ⇒ num_blocks >= 2*min_doppler_coverage / bin_width + 2/N_coh   (2/N_coh rounded up)
    #
    # With sparse divisors that one can be far larger than needed; a smaller one in
    # several narrow passes is then cheaper (`_doppler_search_layout`).
    sampling_frequency_hz = ustrip(Hz, sampling_frequency)
    bin_width = sampling_frequency_hz / samples_per_code
    min_doppler_coverage_hz = ustrip(Hz, min_doppler_coverage)
    (max_doppler_passes === nothing || max_doppler_passes >= 1) || throw(ArgumentError("max_doppler_passes must be nothing or >= 1, got $max_doppler_passes"))
    layout = _doppler_layout === nothing ?
        _doppler_search_layout(samples_per_code, bin_width, min_doppler_coverage_hz,
            num_coherently_integrated_code_periods, max_doppler_passes, length(prns),
            get_chip_rate_to_center_frequency_ratio(signal)) : _doppler_layout
    if isnothing(layout)
        throw(ArgumentError(
            "No valid num_blocks found: samples_per_code=$samples_per_code has no divisor " *
            ">= min_num_blocks=$(_min_num_blocks(min_doppler_coverage_hz, bin_width, num_coherently_integrated_code_periods)). " *
            "This should not happen for standard GNSS sampling frequencies — please file a bug."))
    end
    num_blocks = layout.num_blocks
    num_doppler_passes = layout.num_passes
    doppler_bins_per_pass = layout.bins_per_pass

    block_size = samples_per_code ÷ num_blocks
    double_block_size = 2 * block_size
    # Inner correlation FFT length (`_inner_fft_size`). Any length >= 2·block_size keeps
    # the first `block_size` linear-correlation lags and the IFFT is normalised by the
    # actual length (`_build_coherent_tile!`), so padding changes no result.
    fft_size = _inner_fft_size(double_block_size)
    # One pass's FM-DBZP Doppler FFT length (paper C_fd), and the stitched grid.
    pass_fft_bins = num_coherently_integrated_code_periods * num_blocks
    num_doppler_bins = num_doppler_passes * doppler_bins_per_pass
    pass_row_offset = pass_fft_bins ÷ 2 - doppler_bins_per_pass ÷ 2

    double_block_proto = zeros(ComplexF32, fft_size)
    # `threads = 1`: the transforms are small and `acquire!` already runs one
    # PRN per task — FFTL would otherwise default to `Threads.nthreads()`.
    double_block_fft_plan = plan_fft!(double_block_proto; flags = fft_flag, threads = 1)
    col_proto = zeros(ComplexF32, pass_fft_bins)

    prn_conj_ffts = Dict{Int,Matrix{ComplexF32}}()
    for prn in prns
        _precompute_prn_ffts!(prn_conj_ffts, signal, prn, sampling_frequency,
            samples_per_code, num_blocks, block_size, fft_size, double_block_fft_plan)
    end

    # Doppler grid and the centre frequency each pass is downconverted by.
    doppler_bins = _doppler_grid_hz(layout, bin_width, num_coherently_integrated_code_periods) .* Hz
    doppler_pass_offsets_hz = _doppler_pass_offsets_hz(layout, bin_width,
        num_coherently_integrated_code_periods)

    compensate = _code_doppler_compensation(min_doppler_coverage_hz,
        get_chip_rate_to_center_frequency_ratio(signal), num_coherently_integrated_code_periods,
        bin_width)
    code_doppler_shifts_per_period = compensate ?
        doppler_pass_offsets_hz .* (get_chip_rate_to_center_frequency_ratio(signal) *
            samples_per_code / ustrip(Hz, get_chip_rate(signal))) :
        zeros(Float64, num_doppler_passes)
    code_doppler_phasors = Union{Nothing,Matrix{ComplexF32}}[
        _code_doppler_phasors(fft_size, num_coherently_integrated_code_periods, shift)
        for shift in code_doppler_shifts_per_period]

    segment_length = num_coherently_integrated_code_periods * samples_per_code
    signal_block_ffts = zeros(ComplexF32, fft_size,
        num_coherently_integrated_code_periods * num_blocks * num_noncoherent_integrations *
        num_doppler_passes)
    rotation_search_active = use_secondary_code &&
                             secondary_code_length > 1 &&
                             num_coherently_integrated_code_periods > 1
    num_secondary_rotations = rotation_search_active ? secondary_code_length : 1

    # One column slice per rotation (see the `num_code_phase_bins` field): the same
    # cell count as the LongL5I baseline, so the CFAR statistics match it.
    num_code_phase_bins = rotation_search_active ?
        samples_per_code * num_secondary_rotations : samples_per_code

    sequential_prn_mode = num_noncoherent_integrations == 1
    fftshift_perm = [mod(r - 1 + pass_fft_bins ÷ 2, pass_fft_bins) + 1 for r in 1:pass_fft_bins]
    result_buffers = Union{Nothing,Matrix{Float32}}[nothing for _ in prns]

    # All but the simple path (num_bits == 1, bit_edge_search_steps == 1, no rotation
    # search) is a sign search, run per tile by `_sign_search_tile_power!`.
    sign_search_path_active = num_bits > 1 || bit_edge_search_steps > 1 ||
                              rotation_search_active
    sign_layout = SignSearchLayout(num_bits, num_coherently_integrated_code_periods,
        bit_edge_search_steps, num_blocks)
    modulated_tile_size = sign_search_path_active ? (block_size, pass_fft_bins) : (0, 0)
    # Sign hypotheses per rotation; the max-reduced power tile is needed only
    # when there are several.
    hypotheses_per_rotation = _num_sign_hypotheses(sign_layout)
    hypothesis_power_size = sign_search_path_active && hypotheses_per_rotation > 1 ?
        (block_size, pass_fft_bins) : (0, 0)
    # Segment tiles for the alignments the kernel combines by Gray code.
    num_segment_tiles = _num_segment_tiles(sign_layout)

    # Per-path buffer sizes; see the `AcquisitionScratch` field comments.
    row_sums_len = sequential_prn_mode ? num_doppler_bins : 0
    accumulator_rows = sequential_prn_mode ? 0 : num_doppler_bins
    accumulator_cols = sequential_prn_mode ? 0 : num_code_phase_bins
    col_sums_len = (!sequential_prn_mode || noise_estimator isa GlobalMeanNoiseEstimator) ?
        num_code_phase_bins : 0
    code_drift_shifts_len = sequential_prn_mode ? 0 : doppler_bins_per_pass

    # Sized to the most chunks the PRN loop runs at once (never more than PRNs);
    # see the `thread_scratch` field.
    nthreads = _num_prn_workers(length(prns))
    thread_scratch = map(1:nthreads) do _
        tile = zeros(ComplexF32, pass_fft_bins, block_size)
        tile_t = reshape(tile, block_size, pass_fft_bins)   # shares `tile`'s memory
        AcquisitionScratch(
            plan_bfft!(double_block_proto; flags = fft_flag, threads = 1),
            plan_fft!(col_proto; flags = fft_flag, threads = 1),
            # Two tile-sized work arrays per slot (~2.5× the tile). `FFTL.plan_pass`
            # needs ~0.5× the tile but measured ~4% slower end-to-end (up to ~19% on
            # long coherent integrations).
            plan_fft!(tile_t, 2; flags = fft_flag, threads = 1),
            zeros(ComplexF32, fft_size),
            zeros(ComplexF32, fft_size),
            tile,
            tile_t,
            zeros(Float32, block_size, num_secondary_rotations),
            ones(Int, block_size, num_secondary_rotations),
            zeros(ComplexF32, pass_fft_bins),
            zeros(Float32, accumulator_rows, accumulator_cols),
            zeros(Float32, row_sums_len),
            zeros(Float32, sequential_prn_mode ? pass_fft_bins : 0),
            zeros(ComplexF32, modulated_tile_size),
            zeros(Float32, hypothesis_power_size),
            zeros(Float32, sign_search_path_active ? pass_fft_bins : 0,
                sign_search_path_active ? 2 : 0),
            [zeros(ComplexF32, block_size, pass_fft_bins) for _ in 1:num_segment_tiles],
            ones(Float32, num_segment_tiles),
            zeros(Float32, col_sums_len),
            zeros(Int, code_drift_shifts_len),
        )
    end
    scratch_free = collect(1:nthreads)
    scratch_lock = Threads.SpinLock()

    downconverted_samples = zeros(ComplexF32, segment_length)

    prns_vec = collect(Int, prns)

    dummy_result = AcquisitionResults(
        signal, 0, convert(typeof(1.0Hz), sampling_frequency), 0.0Hz, 0.0, nothing, 0.0dBHz,
        0f0, 0f0, 0, nothing, doppler_bins, num_blocks, block_size, num_secondary_rotations,
        nothing)
    acq_results_buf = Vector{typeof(dummy_result)}(undef, length(prns))

    # ±1 sign patterns per PRN; PRN-independent ones (no rotation, or a shared
    # secondary code) are built once and aliased under every key. A plan for no PRNs
    # needs none, nor the null model below, which only serves the PRNs' results.
    sign_patterns_by_prn = Dict{Int,Matrix{Float32}}()
    if sign_search_path_active
        secondary_code_obj = use_secondary_code ? get_secondary_code(signal) : nothing
        prn_independent = !rotation_search_active ||
                          !(secondary_code_obj isa GNSSSignals.PerPRNSecondaryCode)
        if prn_independent && !isempty(prns)
            shared = sign_patterns(secondary_code_obj, first(prns), 1,
                                   num_secondary_rotations,
                                   num_coherently_integrated_code_periods,
                                   use_secondary_code)
            for prn in prns
                sign_patterns_by_prn[prn] = shared
            end
        else
            for prn in prns
                sign_patterns_by_prn[prn] = sign_patterns(secondary_code_obj, prn,
                    1, num_secondary_rotations,
                    num_coherently_integrated_code_periods, use_secondary_code)
            end
        end
    end

    # Built from rotation 0 of the first PRN: a secondary code multiplies all
    # hypotheses of a rotation alike, so their correlation — all the null model
    # depends on — is the same for every rotation and PRN.
    sign_search_null = if hypotheses_per_rotation > 1 && sign_search_path_active &&
                          !isempty(prns)
        _sign_search_null(sign_patterns_by_prn[first(prns)], sign_layout,
            num_noncoherent_integrations)
    else
        nothing
    end

    plan = AcquisitionPlan(
        signal, convert(typeof(1.0Hz), sampling_frequency),
        samples_per_code, num_code_phase_bins, num_blocks, block_size, num_coherently_integrated_code_periods, num_bits, bit_edge_search_steps, num_noncoherent_integrations,
        prn_conj_ffts,
        double_block_fft_plan,
        doppler_bins,
        num_doppler_passes,
        doppler_bins_per_pass,
        pass_fft_bins,
        pass_row_offset,
        doppler_pass_offsets_hz,
        code_doppler_shifts_per_period,
        code_doppler_phasors,
        signal_block_ffts,
        downconverted_samples,
        fftshift_perm,
        result_buffers,
        prns_vec,
        thread_scratch,
        scratch_free,
        scratch_lock,
        Threads.Atomic{Bool}(false),
        Threads.Atomic{Bool}(false),
        Ref(0),
        acq_results_buf,
        noise_estimator,
        use_secondary_code,
        max_secondary_code_rotations,
        num_secondary_rotations,
        sign_patterns_by_prn,
        sign_search_null,
    )

    _precompile_search(plan)
    _calibrate_preempt_stride!(plan, max_blocking_time)

    return plan
end

# Compile the plan-dependent part of the search now, so the first `acquire!` does
# not pay it once samples are flowing. The search specialises on the plan type
# (which carries the FFT plan types) and FFTL compiles per transform shape, so an
# uncovered plan shape would otherwise compile ~1–2 s on its first scan.
#
# Only what the plan fully determines is compiled, so nothing is guessed: the
# signal-block FFT precompute (on the plan's own `ComplexF32` buffer), the per-PRN
# tile kernels and the interpolation recompute — ~75–80% of the compile time. The
# rest (downconversion, PRN loop, result extraction; ~0.4 s per sample type)
# compiles on the first call or in the caller's precompile workload (guide:
# "Avoiding first-call latency"). For a plan type compiled before, `precompile` is
# a cache lookup.
#
# Skipped while generating a package image, whose workload runs `acquire!` anyway.
#
# Returns whether every `precompile` found its method (`nothing` when skipped).
# `precompile` returns `false` rather than throwing on a stale signature, so the
# test suite pins this to `true`. `_PRECOMPILE_SEARCH[]` exists only for the test
# suite (dozens of plan shapes acquired once or never); it is not an API.
const _PRECOMPILE_SEARCH = Ref(true)

function _precompile_search(plan::AcquisitionPlan)
    _PRECOMPILE_SEARCH[] || return nothing
    ccall(:jl_generating_output, Cint, ()) == 1 && return nothing
    P = typeof(plan)
    S = typeof(_default_scratch(plan))
    fwd = typeof(plan.double_block_fft_plan)
    step_ffts = typeof(_signal_block_ffts_for_step(plan, 1, 1))
    ok = true
    # Both search paths, whichever this plan takes: `_acquire!` branches on
    # `num_noncoherent_integrations` at run time, so its first call compiles
    # the streamed (N_nc == 1) and the multistep (N_nc > 1) kernels alike.
    for ffts in (typeof(plan.signal_block_ffts), step_ffts)
        for phasors in (Nothing, Matrix{ComplexF32})
            ok &= precompile(_precompute_signal_block_ffts!, (ffts,
                Vector{ComplexF32}, Int, Int, Int, Int, Vector{ComplexF32}, fwd,
                Float64, phasors))
        end
    end
    # `nothing`: streamed statistics; a matrix: `store_power_bins = true`.
    ok &= precompile(_acquire_prn_streamed!, (P, S, Int, Nothing))
    ok &= precompile(_acquire_prn_streamed!, (P, S, Int, Matrix{Float32}))
    # The trailing `Int` is the Doppler pass.
    ok &= precompile(_accumulate_prn_step_tiled!, (Matrix{Float32}, step_ffts, P, S, Int, Int, Int))
    # Subsample interpolation without a stored surface (also per Doppler pass).
    ok &= precompile(_recompute_column_power!, (Vector{Float32}, P, S, Int, Int, Int))
    return ok
end

# Turn `max_blocking_time` into `plan.preempt_block_stride`, the number of code
# blocks the per-PRN kernels may run between `yield()`s.
#
# A block (`num_coh*num_blocks` double-block IFFTs plus a `block_size`-column
# reduction) takes a time that depends on sampling rate, Doppler grid, search path
# and machine, so it is measured: time the real per-PRN kernel on the plan's zeroed
# buffers and divide by the blocks timed. `min` over a few passes is the estimate
# of CPU work least perturbed by other load, yet the stride still moves by up to
# ~50% between runs on a busy machine: `max_blocking_time` is a target, not a
# guarantee; verify against a real tracking loop if the deadline is hard. Erring
# high (pass measured slower than it is) only shortens the stride.
function _calibrate_preempt_stride!(plan::AcquisitionPlan, max_blocking_time)
    max_blocking_time === nothing && return plan
    max_blocking_time isa Unitful.Time || throw(ArgumentError(
        "max_blocking_time must be a time quantity (e.g. `100u\"µs\"`) or `nothing`, " *
        "got $(repr(max_blocking_time))"))
    budget_ns = ustrip(Unitful.ns, max_blocking_time)
    budget_ns > 0 || throw(ArgumentError(
        "max_blocking_time must be positive, got $max_blocking_time"))

    # The streamed pass runs every Doppler pass; the multistep timing runs one
    # step of one pass (see `_time_prn_pass_ns`).
    blocks_timed = plan.num_noncoherent_integrations == 1 ?
        plan.num_blocks * plan.num_doppler_passes : plan.num_blocks
    block_ns = _time_prn_pass_ns(plan) / blocks_timed
    # Clamp before narrowing to Int, so no block time or budget can overflow. One
    # block is the finest granularity; a budget of a whole PRN pass or more needs no
    # in-PRN yield, since the between-PRN yield covers it.
    stride = clamp(budget_ns / block_ns, 1.0, Float64(plan.num_blocks * plan.num_doppler_passes))
    plan.preempt_block_stride[] = floor(Int, stride)
    return plan
end

# Wall time in ns of one PRN pass over the plan's zeroed buffers, using the
# per-PRN kernel `acquire!` would run for this plan.
function _time_prn_pass_ns(plan::AcquisitionPlan)
    scratch = _default_scratch(plan)
    prn = first(plan.prns)
    run_one() =
        if plan.num_noncoherent_integrations == 1
            _acquire_prn_streamed!(plan, scratch, prn, nothing)
        else
            accumulator = scratch.noncoherent_accumulator
            fill!(accumulator, 0f0)
            _accumulate_prn_step_tiled!(accumulator,
                _signal_block_ffts_for_step(plan, 1, 1), plan, scratch, prn, 0, 1)
        end
    run_one()   # warm up — the first pass pays cold caches and branch predictors
    best = typemax(UInt64)
    for _ in 1:5
        t0 = time_ns()
        run_one()
        best = min(best, time_ns() - t0)
    end
    return best
end

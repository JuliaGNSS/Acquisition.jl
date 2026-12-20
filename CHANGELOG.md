# Changelog

## [4.1.1](https://github.com/JuliaGNSS/Acquisition.jl/compare/v4.1.0...v4.1.1) (2026-12-20)


### Bug Fixes

* align secondary-code signs to the exact code-period row ([f7c8518](https://github.com/JuliaGNSS/Acquisition.jl/commit/f7c85185ea2a2ae3f6cd11ab78eb43ee843c0e0b))

# [4.1.0](https://github.com/JuliaGNSS/Acquisition.jl/compare/v4.0.1...v4.1.0) (2026-12-07)


### Features

* choose the coherent window from a Doppler bin spacing ([a11d928](https://github.com/JuliaGNSS/Acquisition.jl/commit/a11d928312c22d60467010359817efdd1bc3d8ed))
* report the samples a plan's search reads ([4255e7a](https://github.com/JuliaGNSS/Acquisition.jl/commit/4255e7a34ab9d8240c78afd564c47f98ea14bfd6))

## [4.0.1](https://github.com/JuliaGNSS/Acquisition.jl/compare/v4.0.0...v4.0.1) (2026-12-07)


### Bug Fixes

* plan an empty PRN list on the sign-search path ([ec1c969](https://github.com/JuliaGNSS/Acquisition.jl/commit/ec1c9693cb3ac7ded16b81cd354322103050f1ee))

# [4.0.0](https://github.com/JuliaGNSS/Acquisition.jl/compare/v3.1.0...v4.0.0) (2026-11-29)


* feat!: build on GNSSSignals 5 ([d4be31f](https://github.com/JuliaGNSS/Acquisition.jl/commit/d4be31fd4471a4d3ff68644d250be010446df4e4))
* fix!: count a BeiDou GEO satellite's bits on its D2 rate ([9098b46](https://github.com/JuliaGNSS/Acquisition.jl/commit/9098b462ecd077e885c7371ef9033e13a089f251))
* refactor!: call the GNSS signal a signal, and the samples samples ([4cfbfc4](https://github.com/JuliaGNSS/Acquisition.jl/commit/4cfbfc403864ada7ef3d1efef5112f3d86ed6f8b))
* refactor!: call the non-coherent count num_noncoherent_integrations throughout ([5f93134](https://github.com/JuliaGNSS/Acquisition.jl/commit/5f931349c8ac1d24699a73a65afcab224b0b43b8))
* refactor!: call the searched Doppler grid doppler_bins ([df79538](https://github.com/JuliaGNSS/Acquisition.jl/commit/df7953874c96ec1324cf467c582773311d234801))
* refactor!: call the sign transitions the search spans bits ([b3c2a20](https://github.com/JuliaGNSS/Acquisition.jl/commit/b3c2a20bc207a23f803db5a60fd37d1bfe5d8ef9))
* refactor!: drop the SDR clock plans and the sampling-rate recommender ([388494e](https://github.com/JuliaGNSS/Acquisition.jl/commit/388494e0a7fa06ff46db6ba7f82c08f1540db88b))
* refactor!: export only the names a caller writes ([bab16ea](https://github.com/JuliaGNSS/Acquisition.jl/commit/bab16eaed93b64c52756755ca182200bcb1190bb))
* refactor!: name generate_test_signal's carrier keywords after the carrier ([dc82b32](https://github.com/JuliaGNSS/Acquisition.jl/commit/dc82b32d366fe286d238161add036bd668fecfeb))
* refactor!: spell out the plan's remaining abbreviated names ([d42df14](https://github.com/JuliaGNSS/Acquisition.jl/commit/d42df14b8589dba3edbb74ccc1dbe3542e5887d6))
* refactor!: spell out the sampling and intermediate frequencies ([480db9e](https://github.com/JuliaGNSS/Acquisition.jl/commit/480db9ef5ee1e21f789605cffc633498ce11ca94))
* refactor!: spell the C/N₀ field cn0, in dBHz ([a9086d3](https://github.com/JuliaGNSS/Acquisition.jl/commit/a9086d3a1f99a2d496a987e625649b80778db8c7))


### Bug Fixes

* count a bit's code periods from GNSSSignals ([6bb68cf](https://github.com/JuliaGNSS/Acquisition.jl/commit/6bb68cf0c29f2232658c4694f701287b4700b5c2))
* search a BeiDou GEO satellite without the NH20 code ([fcccbf6](https://github.com/JuliaGNSS/Acquisition.jl/commit/fcccbf6226c3f0a4d9c41279ce446621d675eb3f))


### Features

* build an AcquisitionResults by keyword ([529fe82](https://github.com/JuliaGNSS/Acquisition.jl/commit/529fe8296e3d33124bbcd6ecb3079953f0d6a541))


### BREAKING CHANGES

* AcquisitionPlan's fields avail_prns, samples_per_code_eff
and sig_buf are renamed prns, num_code_phase_bins and downconverted_samples;
read plan.prns.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
* the keyword interm_freq of acquire!, acquire,
acquire_stream! and acquire_stream is renamed intermediate_frequency, and
plan_acquire's tuning_interm_freq is renamed
tuning_intermediate_frequency. AcquisitionPlan's field sampling_freq is
renamed sampling_frequency. Acquisition.generate_test_signal's keywords
and returned fields sampling_freq and interm_freq are renamed
sampling_frequency and intermediate_frequency. The positional arguments
keep their order.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
* AcquisitionResults' field CN0 is renamed cn0 and holds a
dBHz level instead of a Float64; read result.cn0, compare it with dBHz
thresholds (result.cn0 > 35dBHz) and ustrip it for a number in dB-Hz.
Acquisition.generate_test_signal's keyword and returned field CN0 are
renamed cn0, and the returned cn0 is in dBHz.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
* AcquisitionPlan's field doppler_freqs and
AcquisitionResults' field dopplers are renamed doppler_bins.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
* the keyword num_noncoherent_accumulations of
plan_acquire, acquire and acquire_stream, and AcquisitionPlan's
field of that name, are renamed num_noncoherent_integrations, as
AcquisitionResults and cfar_threshold already call it.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
* Acquisition.generate_test_signal's keyword doppler and
returned field doppler are renamed carrier_doppler, and its keyword
phase_offset (radians) is replaced by carrier_phase (cycles); divide by
2π.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
* AbstractNoiseEstimator, PlanInUseError and
generate_test_signal are no longer exported. They are unchanged and
documented; write Acquisition.generate_test_signal etc., or
import them with using Acquisition: generate_test_signal, ….

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
* AcquisitionResults' field system is renamed signal, and so
is AcquisitionPlan's; read result.signal. generate_test_signal returns the
generated samples in the field samples instead of signal; write
(; samples) = generate_test_signal(...). The positional arguments keep their
order.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
* plan_acquire throws an ArgumentError for BeiDou B1I or B3I
when the PRNs mix GEO (1-5, 59-63) and other satellites and
num_coherently_integrated_code_periods exceeds 2; plan the GEO PRNs
separately. It also throws for GEO PRNs whose window is not a whole number
of D2 bits (a multiple of 2 code periods) beyond one bit.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
* AcquisitionPlan's field num_data_bits is renamed num_bits.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
* recommend_sampling_freqs, SamplingFreqRecommendation,
AD9361ClockPlan, AbstractSDRClockPlan, is_valid_sample_rate and
sample_rate_range are removed. Choose a rate whose samples_per_code has
small prime factors, and let plan_acquire pick the layout, with
tune = true to measure it.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
* Acquisition requires GNSSSignals 5. The signals passed to
plan_acquire, acquire and acquire_stream, and held by AcquisitionResults,
are GNSSSignals 5's: GalileoE1B(), GalileoE1C() and GPSL1C_P() now
generate BOC(1,1) replicas, and GalileoE1B(CBOC), GalileoE1C(CBOC) and
GPSL1C_P(TMBOC) the full modulation; the accessors are renamed
(get_chip_rate, get_bit_rate, …). See the GNSSSignals 5 release notes.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

# [3.1.0](https://github.com/JuliaGNSS/Acquisition.jl/compare/v3.0.0...v3.1.0) (2026-11-12)


### Bug Fixes

* allow Acquisition 3 in the documentation environment ([e4d989b](https://github.com/JuliaGNSS/Acquisition.jl/commit/e4d989b436779756bcdfc0a5188e2b2f1bbbdf1b))
* compensate code Doppler within coherent windows ([6a586ee](https://github.com/JuliaGNSS/Acquisition.jl/commit/6a586ee5f19cc0b007d1ec500bb31b7ae226a922))
* select enough code Doppler passes automatically ([3e23880](https://github.com/JuliaGNSS/Acquisition.jl/commit/3e238807f4e6229743bc222e121ddb6af1db8efb))


### Features

* measure acquisition layouts during plan construction ([90f8ded](https://github.com/JuliaGNSS/Acquisition.jl/commit/90f8dedecc26ef7db252e167afb7d8e680710fb8))


### Performance Improvements

* benchmark wide L5 code Doppler searches ([f052838](https://github.com/JuliaGNSS/Acquisition.jl/commit/f052838e8bb059bbe2c6556e22faf667675f8289))
* cache code delays and account for parallel PRN work ([ffb5470](https://github.com/JuliaGNSS/Acquisition.jl/commit/ffb547090fb8231e05db7e7d1c5630383b9445ab))

# [3.0.0](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.10.1...v3.0.0) (2026-11-10)


### Bug Fixes

* **cfar:** average the sign-search null model over column offsets ([383504c](https://github.com/JuliaGNSS/Acquisition.jl/commit/383504c6573b252f17cb1374994a131284eea1fd))
* **cfar:** calibrate the threshold for cells that maximise over sign hypotheses ([5cd0af7](https://github.com/JuliaGNSS/Acquisition.jl/commit/5cd0af744ba3c6d0e88fc0b17ca70982307cf6f1))
* search a bit transition when the coherent window holds one data bit ([318f8b5](https://github.com/JuliaGNSS/Acquisition.jl/commit/318f8b57f958ae52197177d4b5797683e0a25dd4))
* search partial data bits at both window ends, on the sign-search tile kernel ([6a7b607](https://github.com/JuliaGNSS/Acquisition.jl/commit/6a7b6070a0f69effa34c70741e8025d4c40df3d0))


### BREAKING CHANGES

* **cfar:** AcquisitionResults has a new field,
sign_search_null, so its positional constructor takes one more argument.
is_detected and cfar_threshold(result) use a lower threshold after every
sign search (data-bit polarities, bit-edge alignments, rotations × data
bits), so they report detections and false alarms at the requested rate
where they reported almost none before.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
* plan_acquire throws an ArgumentError for
bit_edge_search_steps > 1 on a signal without data bits (e.g. GPS L5Q,
Galileo E1C), and for a bit_edge_search_steps that does not divide a
window shorter than one data bit. Both were accepted before and had no
effect; set bit_edge_search_steps = 1, or pick a divisor of the window.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>

## [2.10.1](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.10.0...v2.10.1) (2026-11-10)


### Performance Improvements

* compute each secondary-code pattern as one Doppler FFT across the tile ([12a300b](https://github.com/JuliaGNSS/Acquisition.jl/commit/12a300bc3ce9d5a62ce7ebab00a11ed0fb4694a0))

# [2.10.0](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.9.2...v2.10.0) (2026-11-09)


### Bug Fixes

* keep Doppler passes to sparse-divisor rates and stop interpolating across the grid edge ([f0a48ce](https://github.com/JuliaGNSS/Acquisition.jl/commit/f0a48ce76f907c04174ccf719cfa412fdaf940b6)), closes [#101](https://github.com/JuliaGNSS/Acquisition.jl/issues/101)


### Features

* split the Doppler search into narrow passes on sparse-divisor rates ([1554f11](https://github.com/JuliaGNSS/Acquisition.jl/commit/1554f117fae79be81715cd423e7ea4f13ba6a906)), closes [#101](https://github.com/JuliaGNSS/Acquisition.jl/issues/101)


### Performance Improvements

* count the per-pass signal preparation and downconvert without per-sample sincos ([ce71ad3](https://github.com/JuliaGNSS/Acquisition.jl/commit/ce71ad328c1e192b0de52fc6d1b328580a54a118))
* precompile the Doppler-pass forms of the per-PRN kernels ([a669158](https://github.com/JuliaGNSS/Acquisition.jl/commit/a66915832634cc4539b31dfb88467c1ed210ed6b))

## [2.9.2](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.9.1...v2.9.2) (2026-11-09)


### Performance Improvements

* compile the plan-dependent search in plan_acquire ([813013c](https://github.com/JuliaGNSS/Acquisition.jl/commit/813013c31b459465f343eb589b426e2afde94040))
* compute FFTs with FFTL and run the Doppler FFT across a transposed tile ([253e84b](https://github.com/JuliaGNSS/Acquisition.jl/commit/253e84b42911eefe1e5b5bbe7b7bc716472e6fd6))

## [2.9.1](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.9.0...v2.9.1) (2026-09-30)

No changes to the package. Replaces the accidental 3.0.0 release.

# [2.9.0](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.8.0...v2.9.0) (2026-09-14)


### Bug Fixes

* give a stream's consumer a way to stop the search ([67ed6e8](https://github.com/JuliaGNSS/Acquisition.jl/commit/67ed6e855be3fee39952b286e9604f4e58d75dae))


### Features

* publish each acquisition result as its PRN finishes ([9827eaf](https://github.com/JuliaGNSS/Acquisition.jl/commit/9827eafc50b52e0df6d8ee3a2878f1fcb217623b)), closes [#8](https://github.com/JuliaGNSS/Acquisition.jl/issues/8) [#16](https://github.com/JuliaGNSS/Acquisition.jl/issues/16)

# [2.8.0](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.7.2...v2.8.0) (2026-09-06)


### Features

* bound how long the PRN loop can hold a thread ([36d5098](https://github.com/JuliaGNSS/Acquisition.jl/commit/36d509861c464ca3bed53a30dd4c9d4b4e308da1)), closes [#89](https://github.com/JuliaGNSS/Acquisition.jl/issues/89)

## [2.7.2](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.7.1...v2.7.2) (2026-09-06)


### Bug Fixes

* drive the per-PRN loop with Threads.[@spawn](https://github.com/spawn) instead of Polyester [@batch](https://github.com/batch) ([be4fc14](https://github.com/JuliaGNSS/Acquisition.jl/commit/be4fc146dfa25e7e72fb50821b86816a4a6b58bf)), closes [#60](https://github.com/JuliaGNSS/Acquisition.jl/issues/60)


### Performance Improvements

* run the last PRN chunk on the calling task ([5b668b6](https://github.com/JuliaGNSS/Acquisition.jl/commit/5b668b6eb9f99d9dc4d0a66f4203596f0a01c365))

## [2.7.1](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.7.0...v2.7.1) (2026-09-03)


### Bug Fixes

* do not name GNSSSignals 4-only signals in the precompile workload ([6853798](https://github.com/JuliaGNSS/Acquisition.jl/commit/685379837b97c8f5b05850e8b9ed994db955f537)), closes [#85](https://github.com/JuliaGNSS/Acquisition.jl/issues/85)

# [2.7.0](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.6.4...v2.7.0) (2026-09-03)


### Features

* precompile acquire for every signal GNSSSignals defines ([b2711ee](https://github.com/JuliaGNSS/Acquisition.jl/commit/b2711ee5d2199527e48cd114894803657fdec350))
* precompile the common acquire shapes ([8afdf26](https://github.com/JuliaGNSS/Acquisition.jl/commit/8afdf26ab5fb0e68a47a87b31b0fc4f781accf42)), closes [GNSSReceiver.jl#107](https://github.com/GNSSReceiver.jl/issues/107)

## [2.6.4](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.6.3...v2.6.4) (2026-08-21)


### Bug Fixes

* **deps:** allow GNSSSignals v4 ([38db88b](https://github.com/JuliaGNSS/Acquisition.jl/commit/38db88bb9a7e3b305560e0e5f7fddfc0fdf80e42))

## [2.6.3](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.6.2...v2.6.3) (2026-08-03)


### Bug Fixes

* divide C/N0 by the coherent integration time, not one code period ([f708f1a](https://github.com/JuliaGNSS/Acquisition.jl/commit/f708f1a6b40448bb1bb6520953f12ebed7ed5e3e)), closes [JuliaGNSS/GNSSReceiver.jl#107](https://github.com/JuliaGNSS/GNSSReceiver.jl/issues/107)

## [2.6.2](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.6.1...v2.6.2) (2026-07-24)


### Bug Fixes

* show all columns and rows in the show-method tables ([444dede](https://github.com/JuliaGNSS/Acquisition.jl/commit/444dede72da58495993a67ba27e743b147725e75))

## [2.6.1](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.6.0...v2.6.1) (2026-07-23)


### Bug Fixes

* rank recommend_sampling_freqs by the column FFT, not the inner FFT ([0347706](https://github.com/JuliaGNSS/Acquisition.jl/commit/0347706df21759a4cd42b8766c844d1c195cda6b))


### Performance Improvements

* pad inner FFT to a smooth size to remove sampling-frequency regression ([1b10d9c](https://github.com/JuliaGNSS/Acquisition.jl/commit/1b10d9cd4698137065fb3474c621ef8186313409))

# [2.6.0](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.5.3...v2.6.0) (2026-07-02)


### Features

* support GNSSSignals 3 ([8710840](https://github.com/JuliaGNSS/Acquisition.jl/commit/87108405db435c0c4ee1f1219f53fcf27399162e))

## [2.5.3](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.5.2...v2.5.3) (2026-07-02)


### Bug Fixes

* index multistep pilot drift by destination Doppler row ([#74](https://github.com/JuliaGNSS/Acquisition.jl/issues/74)) ([455f5b6](https://github.com/JuliaGNSS/Acquisition.jl/commit/455f5b65f7dcc94fde1fe478d12908dc0deceabf)), closes [#62](https://github.com/JuliaGNSS/Acquisition.jl/issues/62)

## [2.5.2](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.5.1...v2.5.2) (2026-07-02)


### Performance Improvements

* PRN-outer multistep — one accumulation surface per slot, not per PRN ([f5feade](https://github.com/JuliaGNSS/Acquisition.jl/commit/f5feade1c1393b7c46391b4693acd75defb9c9f0))
* tile FM-DBZP build+reduce, stream result stats at N_nc=1 ([a134aff](https://github.com/JuliaGNSS/Acquisition.jl/commit/a134aff1f57040f2417e3daadec7a3f6ffa32457))

## [2.5.1](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.5.0...v2.5.1) (2026-06-09)


### Bug Fixes

* count secondary-code rotation expansion in get_num_cells ([#70](https://github.com/JuliaGNSS/Acquisition.jl/issues/70)) ([508a861](https://github.com/JuliaGNSS/Acquisition.jl/commit/508a861e7d9eacab68686ef8cffaa7ae0711787e)), closes [#69](https://github.com/JuliaGNSS/Acquisition.jl/issues/69)

# [2.5.0](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.4.1...v2.5.0) (2026-06-09)


### Bug Fixes

* reject partial secondary-code periods (Doppler sign ambiguity, [#68](https://github.com/JuliaGNSS/Acquisition.jl/issues/68)) ([9d152bd](https://github.com/JuliaGNSS/Acquisition.jl/commit/9d152bde23a6cdb181a242af5a93342c8c23fad9))
* rotation kernel buffer overflow at N >= 2L (data-bit × rotation) ([2201261](https://github.com/JuliaGNSS/Acquisition.jl/commit/2201261b6e8551b1742253eeff67f4ebaefc4a90))


### Features

* expose exact secondary_code_phase in AcquisitionResults ([4466401](https://github.com/JuliaGNSS/Acquisition.jl/commit/4466401baf051c43ad1c23c9ef16cc9449d45c68))


### Performance Improvements

* keep L5I rotation path at baseline speed (PR [#69](https://github.com/JuliaGNSS/Acquisition.jl/issues/69) CI regression) ([0eb991f](https://github.com/JuliaGNSS/Acquisition.jl/commit/0eb991f6c9eb2caa022d510fde7563e4c5dfc89c))

## [2.4.1](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.4.0...v2.4.1) (2026-06-03)


### Performance Improvements

* hard-cap per-thread acquisition scratch with a slot pool (Issue [#60](https://github.com/JuliaGNSS/Acquisition.jl/issues/60)) ([52c2e36](https://github.com/JuliaGNSS/Acquisition.jl/commit/52c2e364c2ddc9a2dbc79eb7217aa96afe71bf37))

# [2.4.0](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.3.3...v2.4.0) (2026-06-02)


### Bug Fixes

* correct half-band Doppler offset on the secondary-code rotation path ([18e143d](https://github.com/JuliaGNSS/Acquisition.jl/commit/18e143d06936c6e657aa790ae797b42f6937cb28)), closes [#65](https://github.com/JuliaGNSS/Acquisition.jl/issues/65)


### Features

* close ~5 dB GPSL5I-rotation sensitivity gap to LongL5I ([5a4578d](https://github.com/JuliaGNSS/Acquisition.jl/commit/5a4578daffd5277cfc3e07ee4e87fe4d05eb54fb))
* secondary-code rotation search with use_secondary_code opt-out and cap ([b58d237](https://github.com/JuliaGNSS/Acquisition.jl/commit/b58d2373858cfa839dc2b3f89c0aa8148702e02f)), closes [hi#level](https://github.com/hi/issues/level) [JuliaGNSS/Acquisition.jl#58](https://github.com/JuliaGNSS/Acquisition.jl/issues/58)


### Performance Improvements

* fold fftshift into sign-search kernels + drop max_buf when bit_edge_search_steps==1 ([b2d524e](https://github.com/JuliaGNSS/Acquisition.jl/commit/b2d524e04abd1931e30b4860aa00d3997b18cd55))
* parallelise rotation-kernel col_idx loop with Polyester [@batch](https://github.com/batch) ([99c0279](https://github.com/JuliaGNSS/Acquisition.jl/commit/99c02794cf62df17f7b19c91d4e1bd5e30011573))


### Reverts

* Revert "perf: parallelise rotation-kernel col_idx loop with Polyester [@batch](https://github.com/batch)" ([0cce813](https://github.com/JuliaGNSS/Acquisition.jl/commit/0cce81389a5104875d651ca71e201cdd5c0fbc1a))

## [2.3.3](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.3.2...v2.3.3) (2026-05-27)


### Bug Fixes

* correct half-band Doppler offset in the sign-search path ([29269f9](https://github.com/JuliaGNSS/Acquisition.jl/commit/29269f92753a8c38aa29410d7ea44828d4ace5cf))

## [2.3.2](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.3.1...v2.3.2) (2026-05-27)


### Performance Improvements

* fuse |x|² + code-drift + fftshift on the multistep simple path ([de0522e](https://github.com/JuliaGNSS/Acquisition.jl/commit/de0522ef35cdf0ffdc786841b8efe79585afc350)), closes [#62](https://github.com/JuliaGNSS/Acquisition.jl/issues/62)

## [2.3.1](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.3.0...v2.3.1) (2026-05-26)


### Performance Improvements

* allocate result_buffers lazily when store_power_bins is set ([9d8d9b2](https://github.com/JuliaGNSS/Acquisition.jl/commit/9d8d9b22dfe1d8a6af90922b12a292e19fc49fc4))
* fuse |x|² + fftshift into accumulator on the N_nc=1 simple path ([2b53632](https://github.com/JuliaGNSS/Acquisition.jl/commit/2b536321fe87150841b51f52ae8aa36bc12203c0)), closes [#60](https://github.com/JuliaGNSS/Acquisition.jl/issues/60)
* process PRNs sequentially when num_noncoherent_accumulations == 1 ([7f15f84](https://github.com/JuliaGNSS/Acquisition.jl/commit/7f15f8487c919ee1bd30785ffca40dfab233cc8b))
* skip per-thread sign-search buffers when the simple path is taken ([eaa2b58](https://github.com/JuliaGNSS/Acquisition.jl/commit/eaa2b585082736ff253aed05274064f786636f3c))

# [2.3.0](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.2.0...v2.3.0) (2026-05-15)


### Features

* **deps:** bump to GNSSSignals v2 and update for renamed API ([2cae67b](https://github.com/JuliaGNSS/Acquisition.jl/commit/2cae67bf8f4e4e7d24d00b0483ae2c453248c6bd))

# [2.2.0](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.1.1...v2.2.0) (2026-05-15)


### Features

* opposite-row noise estimator as CFAR default ([5deabfc](https://github.com/JuliaGNSS/Acquisition.jl/commit/5deabfc84c29528a2bd2e385c6bf8f87418d9978))

## [2.1.1](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.1.0...v2.1.1) (2026-05-02)


### Performance Improvements

* hoist signal-block FFTs out of per-PRN loop and drop dead fill! ([a90e9af](https://github.com/JuliaGNSS/Acquisition.jl/commit/a90e9af5383d7e511ee387c206c8047ffb6b8911))

# [2.1.0](https://github.com/JuliaGNSS/Acquisition.jl/compare/v2.0.0...v2.1.0) (2026-04-30)


### Bug Fixes

* min_doppler_coverage now guarantees both grid ends ([cc10032](https://github.com/JuliaGNSS/Acquisition.jl/commit/cc1003282febd63762c152b4b9c62cbbfc781d7b))


### Features

* add recommend_sampling_freqs with SDR-aware filtering ([dd1219b](https://github.com/JuliaGNSS/Acquisition.jl/commit/dd1219bf20f3b3411a221ad98ef99260d793da3c))

# [2.0.0](https://github.com/JuliaGNSS/Acquisition.jl/compare/v1.7.1...v2.0.0) (2026-04-27)


* feat!: replace acquisition backend with FM-DBZP algorithm ([36f5717](https://github.com/JuliaGNSS/Acquisition.jl/commit/36f571763f94641a7bea5cf8cc949e181f6ae540))


### Bug Fixes

* **docs:** declare Plotly-hit counters global inside for loop ([9c176af](https://github.com/JuliaGNSS/Acquisition.jl/commit/9c176af0eb88aaef183a0d73aa8647f78cb59cf1))


### Performance Improvements

* batched column FFT for pilot path + enable CI multi-threading ([9f05f2c](https://github.com/JuliaGNSS/Acquisition.jl/commit/9f05f2c26cc3d3514242aa7e6be75bae84aab715))
* chunk PRNs across threads to reduce scheduling overhead ([7f4136d](https://github.com/JuliaGNSS/Acquisition.jl/commit/7f4136dd2cbdf0fb7ef91b14e197af4adb19df7b))
* eliminate all allocations in acquire! ([820ffdc](https://github.com/JuliaGNSS/Acquisition.jl/commit/820ffdcd1a150e2a63cf9f6ed1d17a34e0b984b4))
* SIMD-vectorize est_signal_noise_power, fftshift scatter, parallelize results build ([b31d617](https://github.com/JuliaGNSS/Acquisition.jl/commit/b31d617902fd7603234e4645e00587ab326e20a0))
* use Polyester.[@batch](https://github.com/batch) for zero-overhead multi-PRN threading ([42935a6](https://github.com/JuliaGNSS/Acquisition.jl/commit/42935a68df8d9a01d93cee73ad4dbdfb95e82570))


### BREAKING CHANGES

* The public API has been redesigned around the FM-DBZP
(Frequency-domain Modified Double Block Zero Padding) algorithm by
Heckler & Garrison (2009). The old serial Doppler search functions
(AcquisitionPlan, CoarseFineAcquisitionPlan, coarse_fine_acquire) are
removed. Users should migrate to plan_acquire / acquire! / acquire.

## New API

```julia
# Simple one-shot acquisition
results = acquire(system, signal, sampling_freq, 1:32; interm_freq)

# Pre-planned acquisition (reuses FFT plans and allocations)
plan = plan_acquire(system, sampling_freq, collect(1:32))
results = acquire!(plan, signal, 1:32; interm_freq)
```

## Algorithm

FM-DBZP performs a joint 2D search over code phase and Doppler in the
frequency domain. The signal is divided into num_blocks sub-blocks;
a 2D correlation matrix is built via double-block FFTs, then a
column-wise FFT yields the Doppler dimension. This eliminates the
explicit per-Doppler-bin loop of the classical approach.

Key constraints (documented in the guide):
- Doppler bin spacing = 1 / T_coh (finer resolution requires longer
  coherent integration, unlike classical search)
- num_blocks must divide samples_per_code exactly; plan_acquire finds
  the smallest valid divisor automatically
- Data bit handling for GPS L1 C/A: bit_edge_search_steps for sub-bit
  integration, automatic sign-flip search for multi-bit integration
- Pilot channels (GPS L5, Galileo E1): no data bit constraints

## Features

**Multi-threaded PRN loop**: acquire! uses Threads.@threads over PRNs
automatically. Per-thread scratch buffers are allocated at plan_acquire
time (sized by Threads.maxthreadid()). No code changes required — just
start Julia with -t N.

Benchmarks at 1 ms / 4 MHz / 32 PRNs:
- 1 thread:  ~40 ms (same as old implementation)
- 4 threads: ~13 ms (6.6× speedup over 1 thread)
- 8 threads: ~8.5 ms (9.8× speedup over 1 thread)

Old implementation showed no threading benefit (no parallel PRN loop).

**Non-coherent integration**: accumulate power across multiple signal
segments for sensitivity at low CN0:

```julia
plan = plan_acquire(system, sampling_freq, prns;
    num_coherently_integrated_code_periods = 10,
    num_noncoherent_accumulations = 8)
```

**Parabolic sub-sample interpolation** for code phase and Doppler,
with a noise guard that skips interpolation when neighbouring bins are
below sqrt(noise_power) — preventing the estimator from chasing noise:

```julia
results = acquire!(plan, signal, prns; subsample_interpolation = true)
```

**Interactive PlotlyJS surface plots** via Plots.jl recipe:

```julia
result = acquire!(plan, signal, prns; store_power_bins = true)
plot(result[1])          # linear scale
plot(result[1], true)    # dB scale
```

## Performance vs old implementation (same Doppler grid, 1 thread)

| Integration | Speedup |
|-------------|---------|
| 1 ms        | ~1×     |
| 5 ms        | ~10-20× |
| 10 ms       | ~20-37× |
| 20-40 ms    | ~37-52× |

FM-DBZP's advantage grows with integration length because the 2D FFT
cost scales much better than the classical per-Doppler-bin IFFT loop.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>

## [1.7.1](https://github.com/JuliaGNSS/Acquisition.jl/compare/v1.7.0...v1.7.1) (2026-04-01)


### Bug Fixes

* add DBZP validation, update tests for 2N signal requirement ([48dedf3](https://github.com/JuliaGNSS/Acquisition.jl/commit/48dedf303e0e8d5ec951c8156993cac0671a9fc3))
* add default_coherent_samples and prepare_signal_for_dbzp helpers ([f5f06d5](https://github.com/JuliaGNSS/Acquisition.jl/commit/f5f06d523e608dc65551702605f9c4fc94e569b1))
* implement true DBZP with overlapping 2N-sample windows ([5693564](https://github.com/JuliaGNSS/Acquisition.jl/commit/56935644398533c86a2898967d621ee22e1e4c58))
* make benchmarks backward-compatible with pre-DBZP versions ([bfcf0d5](https://github.com/JuliaGNSS/Acquisition.jl/commit/bfcf0d58311376d2f91796895a30a4721bcd5376))
* only repeat signal for DBZP when chunk_samples is one code period ([1a5ef87](https://github.com/JuliaGNSS/Acquisition.jl/commit/1a5ef87cddcd8e425192de23ef07baf251022d01))
* revert test workarounds in calc_powers and ka_acquire tests ([78dc8fb](https://github.com/JuliaGNSS/Acquisition.jl/commit/78dc8fb1087976c8d6b727fbe0d08d2a7151650a))
* revert test workarounds, update multi-period tests for DBZP, add validation test ([5b4246a](https://github.com/JuliaGNSS/Acquisition.jl/commit/5b4246adef768deb9ddd5aea609eddcdc7312e89))
* update benchmarks and docs for DBZP 2N signal requirement ([2031416](https://github.com/JuliaGNSS/Acquisition.jl/commit/20314166e04b638024041bff86992f7e63b0b7b4))
* use default_coherent_samples in convenience functions, pass directly to plan ([dedd7dd](https://github.com/JuliaGNSS/Acquisition.jl/commit/dedd7dd08a484f35f1cf9fd408627b05cf003a52))
* use prepare_signal_for_dbzp in acquire!(::AcquisitionPlan) ([364c11e](https://github.com/JuliaGNSS/Acquisition.jl/commit/364c11eca2adc5c9c7df560aa0e23dc739879d3d))
* use prepare_signal_for_dbzp in acquire!(::CoarseFineAcquisitionPlan) ([aa0985e](https://github.com/JuliaGNSS/Acquisition.jl/commit/aa0985ed23cea31bd3670e050681df2742fd71be))
* use prepare_signal_for_dbzp in acquire!(::KAAcquisitionPlan) ([235ef91](https://github.com/JuliaGNSS/Acquisition.jl/commit/235ef91e1036ef70b31a16465c365924d62f8884))

# [1.7.0](https://github.com/JuliaGNSS/Acquisition.jl/compare/v1.6.0...v1.7.0) (2026-03-31)


### Bug Fixes

* **docs:** add Unitful to docs dependencies for [@example](https://github.com/example) blocks ([e855bde](https://github.com/JuliaGNSS/Acquisition.jl/commit/e855bde552fad75b404f455fff8e3c7a634c35c8))
* normalize peak_to_noise_ratio to χ²(2M) scale for correct CFAR threshold ([99081a4](https://github.com/JuliaGNSS/Acquisition.jl/commit/99081a4b12fde1aaf65522e6ea47b7b8fe2a8ab2))


### Features

* add CFAR detection with peak_to_noise_ratio metric ([7847482](https://github.com/JuliaGNSS/Acquisition.jl/commit/7847482a4810ae4615e0ad29fa4804f125ab4f01))

# [1.6.0](https://github.com/JuliaGNSS/Acquisition.jl/compare/v1.5.0...v1.6.0) (2026-02-27)


### Features

* Doppler batching and fused GPU kernels for KAAcquisitionPlan ([7d27be7](https://github.com/JuliaGNSS/Acquisition.jl/commit/7d27be7cb320f0e498ae3733fb42bccf02b731b2))

# [1.5.0](https://github.com/JuliaGNSS/Acquisition.jl/compare/v1.4.0...v1.5.0) (2026-02-26)


### Bug Fixes

* eliminate benchmark regressions and add DBZP to KA path ([318964f](https://github.com/JuliaGNSS/Acquisition.jl/commit/318964fdcb79aca31be44babc88b091afa44799f))
* include code Doppler in code phase computation ([a61ab93](https://github.com/JuliaGNSS/Acquisition.jl/commit/a61ab93be9b4e94cec5a6cc5eba6c7fe356a8492))


### Features

* add code Doppler compensation to CPU acquisition ([9c2502a](https://github.com/JuliaGNSS/Acquisition.jl/commit/9c2502ac8df0ff1c12e40d633080ec59ab6d9eca)), closes [hi#Doppler](https://github.com/hi/issues/Doppler)
* add code Doppler compensation to KAAcquisitionPlan ([57012f3](https://github.com/JuliaGNSS/Acquisition.jl/commit/57012f3905cab5ae3ee65a89eab068a5efb91cc7))
* add DBZP for linear correlation and fix acquire() code Doppler grid ([eb3bd96](https://github.com/JuliaGNSS/Acquisition.jl/commit/eb3bd9675fcd2fdab3ecafca5db7ad106688b6a0))
* add frequency-domain zero-padding for improved code phase resolution ([b0748dc](https://github.com/JuliaGNSS/Acquisition.jl/commit/b0748dc054a586b6a0917644b11cedd4234511a8))
* pass code_doppler_tolerance through convenience functions ([c52ca4a](https://github.com/JuliaGNSS/Acquisition.jl/commit/c52ca4a4bd7903a4b4575e444793c1495835dd65))


### Performance Improvements

* optimize KA acquire! and tighten test tolerances ([4b0879e](https://github.com/JuliaGNSS/Acquisition.jl/commit/4b0879e272b97a910168bcf2825c0fd9fd9e1a18))

# [1.4.0](https://github.com/JuliaGNSS/Acquisition.jl/compare/v1.3.1...v1.4.0) (2026-02-17)


### Features

* compute Doppler step dynamically from coherent integration time ([60a5b19](https://github.com/JuliaGNSS/Acquisition.jl/commit/60a5b191aa98cf8d07ee89554ba398d84dbe4635))

## [1.3.1](https://github.com/JuliaGNSS/Acquisition.jl/compare/v1.3.0...v1.3.1) (2026-02-17)


### Performance Improvements

* cache FFTW wisdom with Scratch.jl for faster FFT planning ([25a7b06](https://github.com/JuliaGNSS/Acquisition.jl/commit/25a7b0608237632badbce99748353f2ba9d44d60))

# [1.3.0](https://github.com/JuliaGNSS/Acquisition.jl/compare/v1.2.0...v1.3.0) (2026-02-10)


### Features

* add non-coherent integration for signals longer than bit period ([a0dcbc8](https://github.com/JuliaGNSS/Acquisition.jl/commit/a0dcbc808e40f98d013eecf14e431f697b691378))

# [1.2.0](https://github.com/JuliaGNSS/Acquisition.jl/compare/v1.1.0...v1.2.0) (2026-01-26)


### Features

* make acquire! allocation-free for result handling ([55c84b5](https://github.com/JuliaGNSS/Acquisition.jl/commit/55c84b54c7f122cc9881b23e71fca712a1bf2a10))

# [1.1.0](https://github.com/JuliaGNSS/Acquisition.jl/compare/v1.0.0...v1.1.0) (2026-01-14)


### Features

* add KernelAbstractions GPU-accelerated acquisition ([3063bf7](https://github.com/JuliaGNSS/Acquisition.jl/commit/3063bf7ab08c37346469069478bd4eb633a6c7ef))

# [0.3.0](https://github.com/JuliaGNSS/Acquisition.jl/compare/v0.2.2...v0.3.0) (2026-01-12)


### Features

* add Base.show methods for AcquisitionResults ([cfa2441](https://github.com/JuliaGNSS/Acquisition.jl/commit/cfa2441bc6f17cb135496802cecd7b8c6126c3e4))

## [0.2.2](https://github.com/JuliaGNSS/Acquisition.jl/compare/v0.2.1...v0.2.2) (2026-01-10)


### Performance Improvements

* reduce allocations in acquire! from 136 to 20 ([752da10](https://github.com/JuliaGNSS/Acquisition.jl/commit/752da10316b51dffbcd9472ac247e7782c3abbdd))

## [0.2.1](https://github.com/JuliaGNSS/Acquisition.jl/compare/v0.2.0...v0.2.1) (2025-12-11)


### Bug Fixes

* update PrettyTables API for v3 compatibility ([#27](https://github.com/JuliaGNSS/Acquisition.jl/issues/27)) ([07ace33](https://github.com/JuliaGNSS/Acquisition.jl/commit/07ace332538ef697d888d35de90dee32a524afe0))

# [0.2.0](https://github.com/JuliaGNSS/Acquisition.jl/compare/v0.1.2...v0.2.0) (2025-12-09)


### Features

* allow to set minimum doppler and have a better default step ([#26](https://github.com/JuliaGNSS/Acquisition.jl/issues/26)) ([67a48c5](https://github.com/JuliaGNSS/Acquisition.jl/commit/67a48c5853f98eee020544b4fab8dc5d0ab7f95f))

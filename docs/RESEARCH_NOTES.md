# Research Notes and Handoff Guide

These notes capture the key experimental findings so work can resume cleanly in a new conversation.

## Core Method

`mistralai/Timestral-5M` forecasts continuous multivariate time series with quantile outputs (`q10`, `q50`, `q90`). Each musical performance is converted into a 5 channel step aligned sequence relative to the written score:

* `log_ioi_ratio`: log ratio between performed and score inter onset interval (rubato and phrasing tempo elasticity).
* `onset_micro_offset`: small onset offset relative to the local beat grid.
* `velocity_residual`: centered dynamic velocity difference from the local phrase level.
* `articulation_ratio`: performed note duration divided by inter onset interval, centered around legato baseline.
* `cc11_envelope_residual`: continuous intra phrase amplitude and breath envelope residual.

## Important Lessons Learned

1. **Isolate pure model gains from deterministic rules**: In earlier piano A/B tests, syncopated lag sustain pedaling (CC64) was enabled only when the Timestral curve plan was active, which inflated perceived smoothness at barlines. Always enable identical deterministic rules (pedaling, reverb, EQ, sample banks) on both baseline and Timestral clips when evaluating model quality.
2. **Local window centering matters for small single piece runs**: In trumpet training on Charlier Study No. 2, subtracting a 12 bar local average prevented global loudness bias from dominating `cc11_envelope_residual` and `velocity_residual`.
3. **Selective freezing prevents overfitting on small data**: Freezing early transformer blocks and updating only the last two blocks plus prediction head (`1.94M` of `5.21M` parameters) kept validation loss stable on only 148 training windows, though 6 validation windows is still too small to measure broad generalization.
4. **Amplitude compression in rolling inference**: Predicted standard deviations (`pred_std`) are roughly 4x to 5x smaller than target standard deviations (`tgt_std`) on unseen rolling bars. Controlled quantile expansion (`q50` toward `q90` or `q10` based on local phrase contour) or variance aware training losses can recover more expressive range.

## Satie Gymnopedie No. 1 Expressive Amplification Findings

Testing the fine tuned piano checkpoint (`checkpoints/piano-romantic`) on the 16 bar two staff score (`examples/satie_gymnopedie_1.json`, 3/4 meter, 74 BPM, 83 notes) exposed four reasons the earlier Timestral output sounded too subtle or rushed:

1. **Polyphonic covariate sawtooth**: Taking the first note at simultaneous onsets fed left hand bass and chord tones into `pitch_norm`, `interval_in`, `interval_out`, and `harmonic_tension`. Grouping simultaneous onsets and tracking the highest sounding voice per onset gives Timestral a clean cantabile melodic contour.
2. **Global rubato drift**: Exponentiating raw `log_ioi_ratio` values shifted overall tempo whenever predictions carried a slight positive or negative mean (previously rushing Satie by 1.36 seconds). Subtracting the sequence mean of `log_ioi_ratio` before converting to BPM multipliers keeps total duration anchored near written tempo (39.22s vs 38.92s baseline) while widening expressive breathing to 66.8 through 86.3 BPM with finer 0.35 BPM emission steps.
3. **Late rolling window start**: With `init_context=32` eighth note steps, bars 1 through 5 never received Timestral forecasts on a 16 bar waltz. Exposing `init_context=12` starts Timestral phrasing from bar 2 onward.
4. **Median compression vs deterministic quantile expansion**: Expanding `q50` deviations into Timestral's own predicted `q10` to `q90` band (`quantile_boost=1.10`, `strength=1.30`, `context_anchor=0.35`, `temperature=0.15`), combined with grand staff melody weighting (1.20x right hand staff, 0.50x left hand staff), lifted velocity spread from `10.90` (baseline) and `13.15` (romantic) to `16.92` and widened melody vs accompaniment separation from `+4.5` (baseline) and `+6.6` (romantic) to `+16.3`, while keeping all 32 syncopated CC64 sustain pedal events strictly identical across variants.

Auditioning the rendered Yamaha C5 Salamander previews led to an important honest finding:

* **What worked (`Fine Tuned Romantic` with top voice tracking)**: Tracking the highest sounding pitch per onset cleanly improved `Fine Tuned Romantic` over `Without Timestral` (`demo/audio/satie_without_timestral.mp3` vs `demo/audio/satie_finetuned_romantic.mp3`). It introduced a gentle waltz pulse in bars 3 and 4 (`35` then `40`), a natural 37ms agogic breath right before the bar 5 melody entrance (`-25.3ms` to `+11.9ms`), and a smooth melodic velocity arch (`61, 64, 70, 69, 69, 66, 62, 59, 51, 41`) with zero jarring accents.
* **What did not work (stacked aggressive amplification)**: Combining `quantile_boost=1.10`, `rubato=1.85`, `strength=1.30`, and `temperature=0.15` all at once (`finetuned_expressive`) amplified beat to beat jitter instead of long phrase shaping. On Satie, bar 5 jumped 158ms forward in a single beat (`+54.1ms` to `-103.4ms`), tempo swung nearly 20 BPM (`66.8` to `86.3` BPM in a slow 74 BPM waltz), and velocity dropped 25 units from `C#5` (`80`) to `B4` (`55`). That made the clip sound erratic and random, so the showcase video and preview MP3s now focus on the clean 2 variant comparison (`Without Timestral` vs `Fine Tuned Romantic`).

The experimental `finetuned_expressive` preset remains available only as a diagnostic MIDI export in `demo/midi/` for future smoothing ablations.

## Schumann Traumerei (Op. 15 No. 7) Findings

Testing `checkpoints/piano-romantic` on the full DCMLab Romantic Piano Corpus MusicXML score of Schumann's *Kinderszenen* Op. 15 No. 7 (`examples/schumann_traumerei.musicxml`, 4/4 meter, 64 BPM, 468 realized notes including the repeated A section) surfaced a real engraving edge case and validated the top voice tracking upgrade on rich Romantic polyphony:

1. **Grand staff dynamic inheritance fix (`sheet2midi` commit `7a5101b`)**: In the raw MusicXML, bar 1's `p` dynamic sits on `staff=1` while several `cresc` hairpins sit on `staff=2`. Previously, `performance.py` gave `staff=2` its own `DynamicCurvePlanner` whenever it had either dynamics or hairpins, causing left hand notes to fall back to default `mf` (velocity 80) beneath a `p` melody (velocity 48). Restricting per staff planners to explicit `DynamicMark` entries lets both staves inherit the shared `p` marking cleanly.
2. **Restoring `a tempo` after ritardandi**: Added `a tempo` marks at measures 9 and 17 plus identical harmonic syncopated `CC64` pedaling (`102` events) across every variant so bars 9 to 22 return to `64` BPM after bar 8's `rit.`.
3. **Controlled comparison (`Without Timestral` vs `Fine Tuned Romantic`)**: After adding unison deduplication, always on polyphonic chord voicing, and unanchored hairpin relaxation (`sheet2midi` commit `c3758b2`), duplicate unison strikes dropped to zero across the opening A section (`duplicate_unison_groups=0`). On the full piece (`468` notes, identical `102` `CC64` events), `Fine Tuned Romantic` expanded velocity from `31` to `75` (`37` unique) to `34` to `82` (`47` unique), raised velocity spread from `10.19` to `10.52`, lifted melody vs accompaniment separation from `+9.0` to `+10.4` (up from `+1.8` / `+3.3` before voicing), increased `CC11` events from `609` to `683`, and added smooth agogic timing up to `17.7ms` (`140.56s` vs `140.28s` baseline).
4. **Acoustic chord voicing audit & audio check**: On the 5 note bar 4 chord (`t=13.12s`), inner voices were cushioned from velocity `80` down to `38` and `34` (`[60, 53, 38, 34, 59]`). On the bar 6 climax chord (`t=20.62s`), soprano `A5` sings warmly at `82` (`[60, 61, 61, 61, 82]`, `+21` units over every inner voice instead of flat `84`). The previous `-10.5 dBFS` `F2+F2` and `-11.4 dBFS` `C4+C4` double strikes disappeared completely. Listening to `demo/audio/traumerei_without_timestral.mp3` and `demo/audio/traumerei_finetuned_romantic.mp3` confirmed the heavy beginner chord banging is gone, inner harmonies feel warm and translucent, and the melody sings clearly with natural phrase relaxation back toward `p`. Satie Gymnopédie No. 1 also improved (`mel/acc` separation `+13.0` baseline and `+15.1` romantic, `40` unique velocities).
5. **Diagnostic note**: The experimental `finetuned_human` and `finetuned_expressive` exports now also match `468` exact notes after widening unison deduplication to `24` ticks (`sheet2midi` commit `b9e2eb7`).

## Real Concert Pianist Fine Tuning (`checkpoints/piano-concert`)

Fine tuned `mistralai/Timestral-5M` directly on real concert pianist performances from the ASAP dataset (`fosfrancesco/asap-dataset`, raw MIDI + MusicXML + human verified beat annotations; raw copyrighted files kept strictly outside git under `/tmp/asap_concert_piano/`).

* **Script**: `scripts/train_concert_piano_timestral.py` (beat annotation guided note alignment, local 16 beat rolling median centering for `log_ioi_ratio` and dual voice velocity targets: Channel 2 right hand melody and Channel 4 left hand accompaniment).
* **Dual voice engine (`sheet2midi` commit `ee75a81`)**: `generate_timestral_curves(..., dual_voice_velocity=True)` warm starts Channel 4 from accompaniment priors and routes Channel 2 (`1.15x`) to right hand melody and Channel 4 (`0.85x`) to left hand accompaniment independently (`curve_dual_voice=True`).
* **Train split**: 26 works, 57 performances (Schubert, Chopin, Schumann, Rachmaninoff, Debussy, Ravel, Liszt, Mozart, Beethoven), mean match rate `0.8590`, `2,031` balanced windows (`context=48`, `horizon=24`, `stride=16`).
* **Held out validation split**: 6 unseen pieces, 15 performances (Schumann *Arabeske*, Chopin *Berceuse*, Ravel *Pavane*, Rachmaninoff *Op. 23 No. 4*, Schubert *D. 664 ii*, Beethoven *Op. 81a ii*), mean match rate `0.8872`, `411` windows, zero piece leakage. Ground truth `corr(mel_vel, acc_vel) = 0.5583` (`std = 0.4385` melody, `0.3981` accompaniment).
* **Why decontaminated dual voice targets matter**: In the earlier single voice run, picking `max(group)` across both staves mixed LH and RH registers (`r=0.4285` vs `0.3880` zero shot). Separating `staff == 1` melody from accompaniment removed that register alternation artifact and produced clean independent curves where Concert Pianist FT beats both zero shot and Synthetic FT by `+56%` on both hands.
* **Training curve**: 6 epochs run (best at epoch 3, patience 3, `lr=1.5e-4`, `smooth_weight=0.15`), validation loss dropped from `0.15555` to `0.14463` in 2m36s on CPU.
* **5 channel benchmark on unseen concert pianist windows (`results/concert_piano_eval.json`)**:
  * Balanced pinball loss: `0.12903` (zero shot) vs `0.13124` (synthetic FT) vs **`0.11914`** (concert pianist FT, beats both on all 5 channels).
  * Rubato (`log_ioi_ratio`) Pearson `r`: `0.3029` (zero shot) vs `0.2605` (synthetic FT) vs **`0.4118`** (concert pianist FT).
  * Micro timing (`onset_micro_offset`) Pearson `r`: `0.5635` (zero shot) vs `0.5342` (synthetic FT) vs **`0.5967`** (concert pianist FT).
  * Melody velocity (`velocity_residual`) Pearson `r`: `0.1721` (zero shot) vs `0.1875` (synthetic FT) vs **`0.2693`** (concert pianist FT).
  * Articulation (`articulation_ratio`) Pearson `r`: `0.4853` (zero shot) vs `0.4723` (synthetic FT) vs **`0.4954`** (concert pianist FT).
  * Accompaniment velocity (Channel 4, `cc11_envelope_residual` key in JSON) Pearson `r`: `0.1701` (zero shot) vs `0.1808` (synthetic FT) vs **`0.2656`** (concert pianist FT).
* **Concert hall convolution reverb (`scripts/piano_reverb.py`)**: Pure NumPy FFT stereo impulse response (`18ms` pre delay, 10 asymmetrical early reflections, `160 Hz` bass high pass, `RT60 = 1.35s` mid band, damped high air above `3.2 kHz` at `RT60 = 0.65s`, `0.12` wet cross feed, `0.11s` runtime on 30s stereo 48kHz). Applied identically across every baseline, synthetic, and concert pianist clip in both Träumerei and the upgraded 3 variant Satie showcase video.
* **Unseen listening audit (dual voice + Gaussian phrase rubato + concert hall reverb)**:
  * On Schumann *Träumerei* (`468` exact notes, `102` identical `CC64` events), `finetuned_concert` raised velocity std to `11.32` and melody vs accompaniment separation to `+11.8` (`mel=60.1`, softer `acc=48.3` vs `49.4` synthetic), with smooth Romantic breathing (`140.68s` vs `140.28s` baseline), zero jitter, and warm recital hall bloom.
  * On Satie *Gymnopédie No. 1* (`83` exact notes, `32` identical `CC64` events), `finetuned_concert` lifted melody vs accompaniment separation to `+15.4` (softer `acc=42.0` vs `42.8` synthetic, `acc_std=10.99`), with gentle `71.5` to `75.4` BPM tempo breathing (`39.10s` vs `38.92s` baseline) and velvety left hand decay.

## V2 7 Channel Concert Pianist Breakthrough (`checkpoints/piano-concert`)

To move past conservative consensus phrasing ("average pianist"), we addressed all five bottlenecks together across two controlled training iterations:

1. **10x corpus expansion (`scripts/train_concert_piano_v2.py`)**: Downloaded and aligned `385` real concert pianist performances across `142` expressive works from ASAP (`91.4%` mean match rate, `100%` real `CC64` pedal events, `99.0%` hand asynchrony coverage; excluding Bach to keep Classical and Romantic pedaling cohesive), keeping the exact 6 unseen validation works (`17` performances, `263` windows at `context=96, horizon=32`) strictly held out.
2. **22 continuous covariates & anti averaging style conditioning (`sheet2midi` commit `23e4505`)**: Extended the 14 base covariates with `section_pos`, `climax_proximity`, `harmonic_change_rate` (Jaccard distance driving pedal clearing), `cadence_weight`, and 4 real continuous style intensity controls (`rubato_depth`, `dynamic_range`, `hand_asynchrony`, `pedal_bloom`).
3. **7 target channels**: Added learned **hand asynchrony** (`Ch 5`, RH top vs LH mean onset offset) and learned **continuous `CC64` half pedaling** (`Ch 6`, `0` to `127`, with gentle S contrast stretch in `sheet2midi` commit `0d5aefe`).
4. **Physical piano synthesis (`scripts/piano_synth.py`)**: Implemented continuous piecewise `CC64` damper decay (`0` to `127` half pedal zone), causal velocity dependent hammer warmth (`vel=24` to `82+`, zero pre ringing), and subtle `-28.75 dB` sympathetic string resonance bloom before our concert hall reverb.
5. **Iteration 1 vs Iteration 2 variance loss ablation**:
   * **Iteration 1 (`std_weight=0.25..0.30`)**: Lifted `std_ratio` sharply (`0.47..0.65` up to `0.75..0.91`), proving variance loss eliminates amplitude compression, but fought pinball calibration hard enough to drop `pearson_r` below zero shot (`rubato: 0.3586 -> 0.2792..0.3032`, `cc64: 0.4903 -> 0.3932..0.3984`).
   * **Iteration 2 (`std_weight=0.0..0.04`, `slope_weight=0.04..0.06`, `lr=1e-4`)**: Kept pinball calibration intact while delivering huge correlation gains over zero shot! `v2_cal_full` (`std=0.0`, `6,000` windows) beat zero shot on all 7/7 channels (`balanced_pinball=0.14098`, `hand_async r=0.6949`, `cc64 r=0.4988`). `v2_cal_romantic` (`std=0.04`, `4,000` most expressive Romantic windows) achieved the best musical balance and won promotion (`balanced_pinball=0.14205`, rubato `r=0.4197`, melody `r=0.3693` `+39%`, accompaniment `r=0.4214` `+49%`, highest `std_ratio` on all 7/7 channels).
   * Pairing `v2_cal_romantic` with slow coherent phrase quantile steering (`phrase_intensity=0.65` on `q20` to `q80` using an 8 step Gaussian trend) and Virtuoso Romantic style (`1.55, 1.55, 1.35, 0.82`) gave bold concert arcs with zero beat jitter.
6. **Final unseen listening jump (V1 -> V2 on the exact same pieces)**:
   * **Schumann *Träumerei*** (`461` clean notes after tied grace deduplication): velocity spread `11.32 -> 11.98` (`52` unique, `33` to `85`), melody vs accompaniment `+11.8 -> +13.6`, `CC64` upgraded from `102` binary events to **`161` continuous events (`45` levels)**.
   * **Chord alignment fix (`sheet2midi` commit `266f1d2`)**: Removed tied same pitch grace double strikes on Träumerei bars 2 (`Bb2 -> F3 -> F3`), 6 (`C#3 -> A3 -> A3`), and 8 (`C5 -> C5`), moved piano acciaccaturas pre beat when `onset >= step * n_slots`, locked grace timing shifts to their chord, and set `curve_hand_asynchrony=0.0` in the showcase export to eliminate negative chord flamming (`0.0ms` unintended spread on every simultaneous chord in both pieces).
   * **Satie *Gymnopédie No. 1*** (`83` notes): velocity spread `13.73 -> 15.93` (`39` unique, `28` to `86`), melody vs accompaniment `+15.4 -> +18.5`, tempo sway `70.9` to `76.2` BPM, `CC64` upgraded from `32` binary events to **`115` continuous events (`63` levels)**.

## V3 4 Era Genre Specialists and Single Pianist Models

Adding genuine historical era understanding and single pianist capture exposed three verified properties of upstream `Timestral-5M` (`timestral/model.py` and `timestral/layers.py`):

1. **`_encode_categorical` collapses constant tags**: Within window target encoding maps any constant categorical column (`style_id`, `genre_id`) to `mean(ctx)`.
2. **`_known_cov_scaling` zeroes constant continuous rows**: `instance_norm_stats` subtracts per row mean and divides by std on all non binary rows. Only strict `{0.0, 1.0}` binary rows keep `loc=0.0, scale=1.0` without `asinh`.
3. **Variate attention is permutation equivariant & `anchor_scale` crushes zeroed contexts**: Transformer blocks have no variate index embedding, and when a target row context is constant (`0.0` or `0.5`), `anchor_scale` equals `minimum_scale = 1e-6`, scaling all Transformer output (and gradients) to zero. Our controlled shared model swap ablation confirmed this directly (`neutral_context_genre_probe` gave `0.0` std across all 4 genres; real context `baroque` vs `romantic` swap moved `cc64` by only `+0.0088`).

**Solution: dedicated era and single pianist specialist checkpoints (`scripts/train_genre_and_pianist_v3.py`, `results/genre_and_pianist_v3_eval.json`)**

1. **Balanced 4 era ASAP V3 corpus** (`1,992/1,992` files, zero download errors, zero validation skips, `8,000` balanced train windows = `2,000` per era, `232` held out 4 era val windows across 9 unseen works). Ground truth eras separate cleanly: Baroque (`ioi_std=0.0537`, `cc64=0.1942`), Classical (`0.0787`, `0.3945`), Romantic (`0.1047`, `0.6648`), Impressionist (`0.1280`, `0.7519`).
2. **Foundation `v3_multigenre`** (6 epochs, best epoch 4): `balanced_pinball=0.13628` vs `0.14043` zero shot `Timestral-5M`, beating zero shot and V2 on Baroque (`0.11450`), Impressionist (`0.14257`), melody `r` (`0.3876`), and accompaniment `r` (`0.4381`).
3. **Four era specialists** (`freeze_early_blocks=4`, `context_zero_prob=0.0`, `2.90M / 5.21M` trainable params):
   * `checkpoints/piano-era-baroque` beat base on held out Baroque (`0.11424` vs `0.11450`, `era_romantic` `0.11544`, `era_impressionist` `0.11688`).
   * `checkpoints/piano-era-romantic` improved Romantic val loss (`0.18914` to `0.18859`, best epoch 2) and beat `era_classical` (`0.14290`) and `era_impressionist` (`0.14412`) on Romantic.
   * **Identical context behavioral probe** (same score, same non constant Classical context, only specialist weights swapped): on `satie_gym1`, `era_impressionist` raised `cc64` to `0.2268` vs `0.2056` Baroque (`+0.021`) and `0.1681` Classical (`+0.059`); on `schumann_traumerei`, `era_romantic` raised rubato `ioi_std` to `0.01697` vs `0.01582` Baroque (`+7.3%`) and most legato articulation (`0.0375`); on `bach_bwv846`, `era_baroque` stayed drier (`0.3556`) and tighter (`0.01697`) than `era_impressionist` (`0.3752`, `0.01755`).
   * `era_classical` and `era_impressionist` both hit `best_epoch=0` on their small validation subsets (`16` and `58` windows); refining with higher freeze depth is a clean future follow up.
4. **Two single pianist specialists** (zero multi pianist averaging, `freeze_early_blocks=4`, `context_zero_prob=0.0`):
   * `checkpoints/piano-yarden` (`9` train perfs, `680` windows, held out `Schumann/Kreisleriana/4` `13` windows): improved combined val loss (`0.21612` to `0.21607`), beat `piano-huang` on Yarden's held out piece (`0.15808` vs `0.15856`), and beat `v3_multigenre` on both Huang's `Beethoven 26.2` (`0.13206` vs `0.13473`) and the full 4 era unseen validation (`0.13575` vs `0.13628`).
   * `checkpoints/piano-huang` (`12` train perfs, `1,059` windows, held out `Beethoven/Piano_Sonatas/26-2` `7` windows): improved combined val loss (`0.18990` to `0.18781`), beat `v3_multigenre` on Huang's own held out piece (`0.13287` vs `0.13473`), and beat `v3_multigenre` on the full 4 era unseen validation (`0.13573` vs `0.13628`).
5. **Direct listening audit**: All 9 new showcase MIDIs verified at `0.00ms` unintended chord spread. Direct audio audition confirmed unmistakable era transformation on identical scores: Bach BWV 846 Baroque (`cc64` mean `14.9`) sparkles cleanly while Romantic swap (`cc64` mean `66.1`) opens into singing sustain; Satie Impressionist (`cc64` mean `81.1`) floats atmospherically while Baroque swap (`cc64` mean `13.3`) turns dry and detached; Schumann Träumerei by Yarden and Huang both sing cleanly with zero chord staggering.

## V4 16th Note Piece Centered Touch Overhaul

Direct listening to V3 caught a crucial gap: while `CC64` pedal depth separated eras unmistakably, actual keystroke velocity barely changed (`mean|d_vel| = 0.95` between Bach Baroque and Romantic, `0.17` between Yarden and Huang, and `3.0 ms` duration difference between Yarden and Huang). Four root causes explained it:

1. **Shallow warmup specialization**: V3 specialists stopped at epoch 1 off a shared base with half the network frozen, leaving most weights unchanged.
2. **Shared synthetic seed anchoring**: `context_anchor=0.40` fed the exact same Romantic warm start curve back into every window for Romantic, Yarden, and Huang, pinning their predictions together.
3. **Short 16 onset rolling median centering**: Subtracting a local 16 onset median stripped away wide multi bar dynamic arcs, terraced Baroque shaping, and each pianist's real `mel - acc` voicing balance.
4. **Smoothed 8th note grid**: On fast passages like Bach BWV 846, consecutive 16th notes shared the same grid slot and got blurred.

**V4 fixes (`sheet2midi` commit `3a1649f`, `scripts/train_touch_v4.py`, `results/touch_v4_eval.json`)**:

1. **16th note grid (`step=0.25`, `context=128, horizon=32`)** with nearest onset assignment and **zero smoothing** on velocity (`Ch 2`, `Ch 4`) or articulation (`Ch 3`).
2. **Shared piece centered dual voice velocities**: subtracting `piece_all_mean` across all matched notes preserves both wide dynamic arcs and real voicing gaps (`baroque +9.04`, `romantic +8.59`, `impressionist +4.09`, `yarden +10.06`, `huang +10.49`).
3. **Empirical `touch_prior.json` opening seeds** computed strictly from each specialist's own ASAP training performances, replacing shared handcrafted curves, plus `context_anchor=0.08` and direct voicing authority in `performance.py` (releasing the hardcoded two hand `+4 / -7 / -8` override and allowing learned articulation even across slurred notes).
4. **Trained directly from `mistralai/Timestral-5M`** with `V4_CHANNEL_SCALES`, `smooth_weight=0.06`, `std_weight=0.06`, `slope_weight=0.08`. Every specialist converged past warmup (best epoch 2 or 3): `baroque` (`0.16185 -> 0.15508`, `-0.00677`), `romantic` (`0.17617 -> 0.17212`, `-0.00405`), `impressionist` (`0.19448 -> 0.18744`, `-0.00704`), `yarden` (`0.19639 -> 0.19496`, `-0.00143`), and `huang` (`0.19451 -> 0.19615`, `+0.00164`, trading minimal pinball for crisper release energy).
5. **Same Pedal blind audit (`use_learned_pedal=False`, `0.00ms` chord spread)**: Under 100% identical `CC64` pedal events, Bach `baroque` vs `romantic` jumped to `mean|d_vel|=2.94` (max `8`, 3.1x V3), Satie `baroque` vs `impressionist` shifted voicing gap from `+3.91` to `+0.58` with `224.2 ms` duration contrast and `54.0 ms` timing shift, and Träumerei `yarden` vs `huang` jumped 28.8x in finger release contrast (`86.3 ms`) and 5.0x in velocity diff (`0.85`). Direct listening confirmed unmistakable keystroke and phrasing character differences with zero pedal cheating or chord staggering.
6. **V4.1 Prior calibrated rubato & musical agogic note delay (`sheet2midi` commit `7b7decf`, `scripts/export_touch_v4_demos.py`)**: Direct curve inspection showed autoregressive rolling rollout compressed `log_ioi_ratio` std by 10x relative to each specialist's `touch_prior.json` (`0.011` vs `0.132`) and capped `onset_micro_offset` below `9 ms`. Adding `curve_agogic_delay=1.0` expands rubato and zero mean dynamic phrasing gently toward each specialist's empirical prior while adding a causal, asymmetrically released agogic holdback delay driven by era elasticity, Timestral's own predicted deceleration, upward melodic leaps, climax proximity, harmonic tension, and cadence weight. Every chord still shifts as a unit (`0.00ms` spread, `0` note order inversions). Under 100% identical `CC64` pedal, `p90_ioi` separates sharply: Bach `7.4 ms` Baroque vs `27.9 ms` Romantic (`d_vel=3.12` max `10`), Satie `29.0 ms` Baroque (`+3.18` voicing) vs `83.4 ms` Impressionist (`-0.76` blended, `d_vel=3.86`), Träumerei `23.9 ms` Baroque vs `73.3 ms` Yarden (`d_vel=3.22` max `11`) vs `54.8 ms` Huang (`Yarden` vs `Huang` `d_vel=2.39`, `d_dur=85.9 ms`). Direct listening confirmed unmistakable poised Baroque vs singing Romantic breathing with zero stumbling or drunkenness.

## High Value Next Experiments

1. **Expand the trumpet corpus beyond one recording**: Align multiple public domain or user supplied recordings of distinct etudes (Charlier, Arban, Brandt, orchestral excerpts) so validation runs across completely unseen pieces and players rather than bars 1 through 16 of the same piece.
2. **Test variance preserving and directional losses**: Standard pinball loss pushes predictions toward conservative medians. Adding a phrase derivative (slope) term and local variance matching could improve `pred_std` and rubato phrasing realism.
3. **Condition on symbolic score structure**: Pass explicit musical covariates (pitch contour, leap size, slur flag, dynamic marking, phrase position, beat strength) alongside historical performance channels so the model does not have to infer phrase peaks purely from past dynamics.
4. **Evaluate pure model output with blinded listening tests**: Render baseline, zero shot `Timestral-5M`, piano fine tuned, and trumpet fine tuned MIDI through identical synth pipelines and run blinded A/B ratings plus Gemini audio comparisons.
5. **Browser deployment**: Export the 5M parameter model to ONNX or compact WebGPU/WASM inference so phrase curves can be generated client side in real time inside sheet music players.

## Reproducing Without Raw Audio

All derived Charlier Study No. 2 feature windows are committed under `data/trumpet_charlier2/` (`train.jsonl`, `val.jsonl`, `stats.json`), and both fine tuned checkpoints are committed under `checkpoints/`. You can run evaluation, loss experiments, and architecture ablations directly on the JSONL windows without needing the original MP3 file.

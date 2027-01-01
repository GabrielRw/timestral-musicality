<p align="center">
  <img src="docs/assets/logo.png" alt="timestral-musicality" width="640">
</p>

<h1 align="center">timestral-musicality</h1>

<p align="center">
  <b>Expressive musicality experiments fine tuning Mistral Timestral 5M on piano and trumpet performances.</b><br>
  Repurposing a 5M parameter time series forecaster to predict rubato, micro timing, dynamics, articulation, and breath expression.
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-blue?style=flat-square"></a>
  <img alt="Model: Timestral 5M" src="https://img.shields.io/badge/Model-Timestral_5M-f59e0b?style=flat-square">
  <img alt="Checkpoints: Concert + Piano + Trumpet" src="https://img.shields.io/badge/Checkpoints-Concert_%2B_Piano_%2B_Trumpet-7c3aed?style=flat-square">
  <img alt="Demos: Satie + Schumann + Bach + Charlier" src="https://img.shields.io/badge/Demos-Satie_%2B_Schumann_%2B_Bach_%2B_Charlier-16a34a?style=flat-square">
  <img alt="Studio: Interactive A/B" src="https://img.shields.io/badge/Studio-Interactive_A%2FB-0f172a?style=flat-square">
</p>

<p align="center">
  <a href="#-highlights">Highlights</a> ·
  <a href="#-satie-gymnopédie-no-1-showcase">Satie</a> ·
  <a href="#-schumann-träumerei-op-15-no-7">Träumerei</a> ·
  <a href="#-get-started">Get started</a> ·
  <a href="#-how-it-works">How it works</a> ·
  <a href="#-checkpoints--benchmarks">Checkpoints</a> ·
  <a href="#-research-notes">Research</a>
</p>

<p align="center">
  <img src="docs/assets/satie-preview.png" alt="Satie Gymnopedie No. 1 comparison preview" width="880">
</p>

<p align="center"><sub>Satie Gymnopédie No. 1 showcase (bars 3 to 9, physical Yamaha C5 Salamander synth with continuous half pedaling and concert hall reverb): V2 <code>Timestral-5M</code> concert pianist shaping right hand melody, left hand chords, rubato, and continuous <code>CC64</code> pedal depth.</sub></p>

---

### 📰 What's new

* **V5.1 Hybrid: `Timestral-5M` + 6 Pure NumPy Musical Floors (`src/timestral_musicality/v5/`, `checkpoints/v5-forests/`)** · Adapted key architectural layers from [microbians/humanizer](https://github.com/microbians/humanizer) (MIT License; ASAP trained weights follow CC BY-NC-SA 4.0) into 6 pure NumPy tree ensembles (`1.32 MB` total, zero `scikit-learn` or PyTorch needed at inference) fused directly on top of our `Timestral-5M` specialists or run standalone on any `.mid` file via `timestral-humanize-midi`:
  * Trained on **220 aligned ASAP concert performances across 95 pieces** (`480,616` voicing notes, `299,256` chord notes for micro asynchrony, `99,819` beat rubato rows, `112,071` beat loudness rows, `335,972` chords for sustain pedal, `1,838` repeated phrase transitions) with strict piece level holdouts (`93.1%` val note match rate):
    * **Polyphonic voicing (`voicing.npz`, `97 KB`):** **`0.653`** median correlation on unseen pieces (`6.27` velocity MAE vs `8.04` flat score). Fixed unison voice alignment (`473` table rows vs `461` realized notes on *Träumerei*) and added variance restoration, lifting *Träumerei* melody separation from `12.21` to **`22.70`** (vs `21.86` for `microbians/humanizer` 1.0) and *Satie* to **`19.09`** (vs `15.17`).
    * **Chord micro asynchrony (`asynchrony.npz`, `87 KB`):** **`0.377`** median correlation on unseen chords (`11.64 ms` MAE vs `12.80 ms` flat), adding era bounded hand spread (`18.13 ms` median on *Träumerei*, `17.46 ms` on *Satie*, `0.00 ms` on arpeggiated Bach).
    * **Consensus phrase breathing (`breath.npz`, `66 KB` + `breath_loud.npz`, `68 KB`):** **`0.354`** rubato correlation and **`0.303`** loudness swell correlation on unseen pieces using Krumhansl 24 key harmony and cyclic 2, 4, 8, and 16 bar phrase phase features.
    * **Learned DP sustain pedaling (`foot.npz`, `101 KB` + `pedalling.py`):** **`96.7%` median** chord agreement on unseen pieces, producing **`8` half pedal clears (`CC64 = 58`)** on *Träumerei*, **`2`** on *Satie*, and historically authentic **`14.9%`** Baroque pedal usage on Bach BWV 846 (vs `95.8%` in `humanizer` 1.0).
    * **Repeated phrase variation (`repeats.npz`, `898 KB`) & direct `.mid` CLI:** Detects exact or transposed multi bar repeats and runs standalone on quantized `.mid` files via `timestral-humanize-midi in.mid out.mid --composer Chopin --bpm 60`.
  * **Controlled A/B vs `microbians/humanizer` 1.0 (`22.16 MB` vs `67.93 MB`, 4x to 18x faster on CPU):** Full telemetry in [results/v5_vs_humanizer_ab.json](results/v5_vs_humanizer_ab.json) · [results/v5_hybrid_eval.json](results/v5_hybrid_eval.json) · [demo/audio/bach_bwv846_v5_hybrid.mp3](demo/audio/bach_bwv846_v5_hybrid.mp3) · [demo/audio/satie_gym1_v5_hybrid.mp3](demo/audio/satie_gym1_v5_hybrid.mp3) · [demo/audio/traumerei_yarden_v5_hybrid.mp3](demo/audio/traumerei_yarden_v5_hybrid.mp3)

#### Side by side benchmarks vs `microbians/humanizer` 1.0 (V5.3 deterministic)

All V5.3 pipelines (`realize_score_v5` and `timestral-humanize-midi`) are **100% deterministic**: zero random seeds and byte for byte identical MIDI output across runs (verified by `test_v5_strict_determinism`).

1. **Core pieces (Timestral V5.3 Hybrid `22.16 MB` vs `microbians/humanizer` 1.0 `67.93 MB`, identical Salamander synth, [results/v5_vs_humanizer_ab.json](results/v5_vs_humanizer_ab.json)):**

| Piece | Dataset overlap | Melody minus accomp (V5.3 / HZ) | Chord spread med ms (V5.3 / HZ) | IOI CV (V5.3 / HZ) | Half pedal clears (V5.3 / HZ) | Cold CPU s (V5.3 / HZ) |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| Schumann Träumerei | Unseen for both | **22.87** / 21.86 | **18.50** / 26.56 | 0.577 / **0.794** | **8** / 0 | **0.67** / 3.97 |
| Satie Gymnopédie No. 1 | Unseen for both | **19.04** / 15.17 | **17.19** / 23.96 | 0.300 / **0.600** | **2** / 0 | **0.17** / 3.07 |
| Bach BWV 846 | Inside ASAP v1.0 for HZ | 0.00 / 0.00 | 0.00 / 0.00 | 0.083 / **0.182** | 0 / 0 (14.9% / 95.8% down) | **1.36** / 4.58 |

2. **3 unseen MIDI pieces (Raw MIDI vs standalone deterministic `timestral-humanize-midi` V5.3 `1.35 MB` vs `microbians/humanizer` 1.0 `67.93 MB` vs Real Concert Pianist, [results/unseen_v51_vs_humanizer.json](results/unseen_v51_vs_humanizer.json)):**

V5.3 ignores noisy raw input MIDI velocity jumps by default (opt in via `--keep-input-vel`), preserves zero tick grace notes (`1,759/1,759` Chopin, `1,857/1,857` Ravel, `1,339/1,339` Rachmaninoff), adds deterministic era calibrated finger legato overlap (`1.42x` Romantic, `1.38x` Impressionist, `1.00x` Baroque), raises broken arpeggio voicing contrast, and locally detrends `breath.npz` rubato so openings never rush. On Rachmaninoff Op. 23 No. 4 (opening 35s), V5.3 matches real pianist Morozov's intimate velocity arc (`41.9 -> 52.1` vs `40.5 -> 47.7`) and `humanizer`'s finger legato (`479 ms` vs `475 ms`) in `0.345s` on CPU.

| Piece | Raw MIDI vel std / mel minus acc | V5.3 vel std / mel minus acc / spread / half pedal | `humanizer` 1.0 vel std / mel minus acc / spread / half pedal | Real pianist vel std / mel minus acc / spread | Our committed clips |
| --- | :---: | :---: | :---: | :---: | --- |
| Chopin Berceuse Op. 57 | 8.08 / 4.65 | 9.36 / 10.74 / **18.75 ms** / **163** | 15.07 / **19.58** / 19.27 ms / 21 | 14.90 / 14.02 / 15.62 ms | [Raw](demo/audio/chopin_berceuse_raw.mp3) · [V5.3](demo/audio/chopin_berceuse_v51.mp3) |
| Ravel Pavane | 21.23 / -0.69 | 11.22 / **17.23** / **17.19 ms** / **54** | 19.84 / 17.70 / 25.00 ms / 3 | 17.35 / 9.95 / 21.37 ms | [Raw](demo/audio/ravel_pavane_raw.mp3) · [V5.3](demo/audio/ravel_pavane_v51.mp3) |
| Rachmaninoff Op. 23 No. 4 | 27.47 / -2.75 | 10.78 / **13.95** / **18.75 ms** / **63** | 17.06 / 17.13 / 25.00 ms / 4 | 13.64 / 10.73 / 18.70 ms | [Raw](demo/audio/rach_op23_4_raw.mp3) · [V5.3](demo/audio/rach_op23_4_v51.mp3) |

* **True side by side Träumerei video (`demo/video/traumerei_original_vs_timestral_v4.mp4`)** · Mistral styled split screen (`2.73 MB`, `75.4s`, pickup and bars 1 to 8, `119` exact notes) placing an honest full duration `Original Raw MIDI` (flat `vel=64`, fixed `64 BPM`, no pedal) directly beside `Timestral 5M V4 Yarden + VirtuosoNet Pedal` (`vel=32..88` with `43` unique values, singing voicing `+10.53`, breathing `43.9..74.7 BPM`, `126` continuous `CC64` pedal events in clip, `779` events across `57` depths full piece).
* **True side by side Satie video (`demo/video/satie_original_vs_impressionist.mp4`)** · Split screen comparison (`2.16 MB`, `65.2s`, bars 1 to 12) placing `Original Raw MIDI` (flat `vel=64`, fixed `74 BPM`, no pedal) directly beside `Timestral 5M V4 Impressionist` (`vel=15..70`, watercolor voicing `-0.76`, breathing `68.2..84.3 BPM`, sustaining left hand at `1189 ms` mean hold, `32` syncopated `CC64` pedal events at mean `63.5/127`, `0.00 ms` chord spread).
* **V4 16th note piece centered touch specialists (`checkpoints/piano-touch-*`)** · Addressed the honest listening critique of V3 (where `CC64` pedal depth carried most of the difference while keystroke velocities moved under `1` unit). Moved to a **16th note grid (`step=0.25`)**, **shared piece centered dual voice velocities**, **unsmoothed finger attacks and releases**, **empirical `touch_prior.json` opening seeds**, and **prior calibrated rubato with musical agogic note delay (`curve_agogic_delay=1.0`)**. Even under **100% identical `CC64` pedal** with **`0.00ms` chord spread** and **`0` inversions**, Bach `p90_ioi` expands **3.8x** (`7.4 ms` Baroque vs `27.9 ms` Romantic, `d_vel=3.12` max `10`), Satie shifts from **`+3.18` bright solo** to **`-0.76` watercolor blend** (`p90_ioi` `29.0` vs `83.4 ms`), and Yarden vs Huang Träumerei jumps **14x** in velocity diff (`2.39`, max `10`) and **29x** in finger legato contrast (`85.9 ms`). Watch [demo/video/mistral_same_pedal_touch_showcase.mp4](demo/video/mistral_same_pedal_touch_showcase.mp4) and explore [results/touch_v4_eval.json](results/touch_v4_eval.json).
* **V3 4 era genre specialists & single pianist models (`checkpoints/piano-era-*`, `checkpoints/piano-yarden`, `checkpoints/piano-huang`)** · Trained a balanced `8,000` window 4 era foundation (`2,000` windows each across Baroque, Classical, Romantic, and Impressionist from `1,992` ASAP files), then selectively froze early blocks (`freeze_early_blocks=4`) to create **4 dedicated era specialists** (`baroque`, `classical`, `romantic`, `impressionist`) and **2 true single pianist specialists** (`Yarden` and `Huang`, zero multi pianist averaging). Proved why dedicated specialists outperform naive single model covariate tags (`instance_norm_stats` zeroes constant continuous covariates, variate attention is permutation equivariant, and `anchor_scale` collapses constant cold start contexts to `1e-6`). Watch [demo/video/mistral_genre_and_pianist_showcase.mp4](demo/video/mistral_genre_and_pianist_showcase.mp4) and explore [results/genre_and_pianist_v3_eval.json](results/genre_and_pianist_v3_eval.json).
* **V2 7 channel concert pianist model (`checkpoints/piano-concert`)** · Scaled training to **174 expressive Romantic performances across 79 works** (from a `385` performance / `142` work [ASAP](https://github.com/fosfrancesco/asap-dataset) corpus with `91.4%` mean match rate and `100%` real `CC64` pedal data). Added longer memory (`context=96, horizon=32`), 4 architectural/harmonic covariates, 4 continuous style intensity covariates (to avoid averaging interpretations), learned **hand asynchrony**, learned **continuous `CC64` half pedaling**, and slow coherent phrase quantile steering. Beats zero shot `Timestral-5M` decisively on held out unseen works (`0.14205` vs `0.14647` balanced pinball, **`+17%` rubato**, **`+39%` melody velocity**, **`+49%` accompaniment velocity**).
* **Physical piano synth (`scripts/piano_synth.py`)** · Added continuous `CC64` half pedaling damper decay (`0` to `127`), smooth velocity dependent hammer warmth, subtle sympathetic string resonance, and 3 band damped concert hall convolution reverb (`scripts/piano_reverb.py`), shared identically across every variant in all videos and audio previews.
* **Mistral styled 3 step progression video & refreshed showcases** · Rebuilt [demo/video/mistral_3step_piano_showcase.mp4](demo/video/mistral_3step_piano_showcase.mp4) (`6.5 MB`, `171.1s`), [demo/video/schumann_traumerei_comparison.mp4](demo/video/schumann_traumerei_comparison.mp4) (`4.4 MB`, `107.1s`), and [demo/video/satie_gymnopedie1_comparison.mp4](demo/video/satie_gymnopedie1_comparison.mp4) (`2.3 MB`, `63.2s`) with continuous `CC64` pedal height lanes so viewers can literally see AI learned half pedaling vs deterministic binary barline pedal.

## ✨ Highlights

* 🎹 **Five continuous expression channels.** Predicts `log_ioi_ratio` (rubato), `onset_micro_offset` (micro timing), `velocity_residual` (dynamic shaping), `articulation_ratio` (legato to detached duration), and `cc11_envelope_residual` (phrase breath envelope) relative to the written score.
* 🎼 **Polyphonic top voice awareness.** Groups simultaneous piano onsets and tracks the highest sounding pitch so melody contour, leaps, and harmonic tension stay smooth across grand staff textures.
* 🎺 **Three fine tuned checkpoints.** Ships `checkpoints/piano-concert` (trained on real ASAP concert pianists), `checkpoints/piano-romantic` (synthetic baseline), and `checkpoints/trumpet-aubier` (20 MB `model.safetensors` each), ready to load directly on CPU without raw copyrighted audio.
* 🎧 **Controlled A/B listening tests.** Enforces identical deterministic rules (syncopated `CC64` pedaling, sample bank, and mastering chain) between baseline and Timestral outputs so audible differences reflect the model alone.
* 🎛️ **Interactive browser studio.** Switch live between Satie Gymnopédie No. 1, Bach BWV 846, polyphonic piano, Charlier Study No. 2, and every Timestral variant with synced velocity and `CC11` visualization.
* 🔬 **Honest research notes.** Documents both what worked (rolling window anchoring, meter aware covariates, top voice tracking) and what did not (aggressive beat level quantile amplification sounded jittery and random on Satie).

## 🎹 Satie Gymnopédie No. 1 showcase

Full 16 bar comparison (3/4 meter, 74 BPM, 83 notes, rendered through the shared physical Yamaha C5 Salamander synth and concert hall reverb):

| Metric (16 bars) | Without Timestral | Synthetic FT | Concert Pianist V2 |
| --- | --- | --- | --- |
| Velocity range (unique) | 27 to 70 (24) | 28 to 77 (40) | **28 to 86 (39)** |
| Velocity spread (std) | `12.06` | `13.91` | **`15.93`** |
| Melody vs accompaniment | `+13.0` | `+15.1` | **`+18.5`** |
| Tempo breathing (BPM) | `74.0` (fixed) | `74.0` (fixed) | **`70.9` to `76.2`** |
| Total duration | `38.92s` | `39.02s` | `39.16s` |
| CC64 sustain pedal | 32 binary | 32 binary | **115 continuous (63 levels)** |
| CC11 expression events | 132 | 144 | 137 |

Listening highlights:

* Luminous singing right hand floating high over hushed, velvety left hand waltz chords (**`+18.5`** melody vs accompaniment separation, `std=15.93`).
* Continuous AI learned half pedaling (`115` events across `63` depth levels) clears harmonic changes cleanly while keeping lush acoustic shimmer.
* Unhurried `70.9` to `76.2` BPM phrase sway trained on expressive Romantic concert pianists with zero beat jitter.

Watch, listen, and inspect the Satie assets:

* **Comparison video**: [demo/video/satie_gymnopedie1_comparison.mp4](demo/video/satie_gymnopedie1_comparison.mp4) (3 variant comparison, bars 3 to 9) · [demo/video/satie_original_vs_impressionist.mp4](demo/video/satie_original_vs_impressionist.mp4) (true split screen: Raw MIDI vs V4 Impressionist, bars 1 to 12)
* **Audio previews**: [demo/audio/satie_original_raw_midi.mp3](demo/audio/satie_original_raw_midi.mp3) · [demo/audio/satie_impressionist_v4.mp3](demo/audio/satie_impressionist_v4.mp3) · [demo/audio/satie_without_timestral.mp3](demo/audio/satie_without_timestral.mp3) · [demo/audio/satie_finetuned_romantic.mp3](demo/audio/satie_finetuned_romantic.mp3) · [demo/audio/satie_finetuned_concert.mp3](demo/audio/satie_finetuned_concert.mp3)
* **Score & MIDIs**: [examples/satie_gymnopedie_1.json](examples/satie_gymnopedie_1.json) · `demo/midi/satie_gym1_*.mid`

## 🌙 Schumann Träumerei (Op. 15 No. 7)

Full piece comparison (Kinderszenen Op. 15 No. 7, 4/4 meter, 64 BPM, 461 notes, completely unseen by every model, rendered through the shared physical Yamaha C5 Salamander synth and concert hall reverb):

| Metric (full piece) | Without Timestral | Synthetic FT | Concert Pianist V2 |
| --- | --- | --- | --- |
| Velocity range (unique) | 31 to 75 (37) | 34 to 82 (47) | **33 to 85 (52)** |
| Velocity spread (std) | `10.19` | `10.52` | **`11.98`** |
| Melody vs accompaniment | `+9.0` | `+10.4` | **`+13.6`** |
| Onset timing shift (max abs) | `0.0ms` | `17.7ms` | `136.0ms` |
| Total duration | `140.28s` | `140.56s` | `140.77s` |
| CC64 sustain pedal | 102 binary | 102 binary | **161 continuous (45 levels)** |
| CC11 expression events | 609 | 683 | 602 |

Testing Träumerei uncovered and fixed four causes of heavy beginner like chords in `sheet2midi` (`performance.py` and `dynamics.py`): grand staff dynamic inheritance, simultaneous unison pitch deduplication (`<= 24` ticks for rolled chords), always on polyphonic chord voicing across both baseline and Timestral, and relaxing unanchored `cresc` hairpins back toward `p`. We also deduplicated tied same pitch grace notes (`ornaments.py`), moved piano acciaccaturas pre beat, and locked chord onsets cleanly together (`0.0ms` unintended chord spread). Upgrading to V2 `checkpoints/piano-concert` adds learned continuous `CC64` half pedaling (`161` events, `45` levels), slow coherent phrase steering, and lifts melody vs accompaniment separation to **`+13.6`** (`std=11.98`, `52` unique velocities) while keeping overall tempo tightly grounded (`140.77s` vs `140.28s` baseline).

Watch, listen, and inspect the Träumerei assets:

* **Comparison video**: [demo/video/traumerei_original_vs_timestral_v4.mp4](demo/video/traumerei_original_vs_timestral_v4.mp4) (true split screen: Raw MIDI vs Timestral V4 Yarden + VirtuosoNet Pedal, pickup and bars 1 to 8) · [demo/video/schumann_traumerei_comparison.mp4](demo/video/schumann_traumerei_comparison.mp4) (3 variant comparison, pickup and bars 1 to 8)
* **Audio previews**: [demo/audio/traumerei_original_raw.mp3](demo/audio/traumerei_original_raw.mp3) · [demo/audio/traumerei_timestral_v4_vn_pedal.mp3](demo/audio/traumerei_timestral_v4_vn_pedal.mp3) · [demo/audio/traumerei_without_timestral.mp3](demo/audio/traumerei_without_timestral.mp3) · [demo/audio/traumerei_finetuned_romantic.mp3](demo/audio/traumerei_finetuned_romantic.mp3) · [demo/audio/traumerei_finetuned_concert.mp3](demo/audio/traumerei_finetuned_concert.mp3)
* **Score & MIDIs**: [examples/schumann_traumerei.musicxml](examples/schumann_traumerei.musicxml) (source: [DCMLab Romantic Piano Corpus](https://github.com/DCMLab/romantic_piano_corpus) via [piano_corpora_dcml](https://github.com/fosfrancesco/piano_corpora_dcml)) · `demo/midi/traumerei_*.mid`

## 🚀 Get started

```bash
git clone https://github.com/GabrielRw/timestral-musicality.git
cd timestral-musicality
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

<details>
<summary><b>Launch the interactive A/B Studio</b></summary>

```bash
python3 scripts/demo_server.py
```

Open `http://127.0.0.1:8765/demo.html` to switch live between Satie Gymnopédie No. 1, Bach Prelude in C (BWV 846), polyphonic piano, Charlier Study No. 2, and expressive trumpet across every variant. If local Salamander piano samples are absent, the studio falls back automatically to built in WebAudio synthesis.
</details>

<details>
<summary><b>Inspect evaluation metrics without raw audio</b></summary>

```bash
python3 -c "import json; print(json.dumps(json.load(open('results/trumpet_timestral_eval.json'))['rolling_bars1_16'], indent=2))"
```
</details>

<details>
<summary><b>Re export demos and render Salamander comparison videos</b></summary>

```bash
export SHEET2MIDI_DIR=/path/to/sheet2midi
export TROMPETBOX_DIR=/path/to/TrompetBox
export SALAMANDER_DIR=/path/to/salamander
export REFERENCE_TRUMPET_AUDIO=/path/to/reference.mp3

python3 scripts/export_trumpet_demo.py
python3 scripts/render_satie_comparison_video.py
python3 scripts/render_traumerei_comparison_video.py
```
</details>

## 🧠 How it works

```mermaid
flowchart LR
  A["ScoreIR<br/>(MusicXML / JSON)"] --> B["Top voice covariates<br/>(14 cont + 4 cat)"]
  B --> C["Rolling Timestral 5M<br/>(anchored windows)"]
  C --> D["5 expressive channels<br/>(rubato, timing, vel, art, CC11)"]
  D --> E["SMF Type 1 MIDI<br/>(identical CC64 pedal)"]
  E --> F["A/B Studio & video<br/>(Salamander / WebAudio)"]
```

| Path | Responsibility |
| --- | --- |
| `src/timestral_musicality/` | Core inference (`timestral_curves.py`), dataset alignment (`dataset.py`), piano fine tuning (`finetune_piano.py`), and trumpet adaptation (`finetune_trumpet.py`) |
| `checkpoints/piano-touch-*` | Five V4 16th note piece centered touch specialists (`baroque`, `romantic`, `impressionist`, `yarden`, `huang`) trained directly from `mistralai/Timestral-5M` with empirical `touch_prior.json` opening seeds and unsmoothed note attacks |
| `checkpoints/piano-era-*` | Four V3 era specialist `Timestral-5M` checkpoints (`baroque`, `classical`, `romantic`, `impressionist`) adapted from the balanced `8,000` window 4 era foundation (`freeze_early_blocks=4`) |
| `checkpoints/piano-yarden/` | Single pianist V3 specialist trained solely on Yarden (`Schumann` Kreisleriana, `Chopin`, `Haydn`; `Schumann/Kreisleriana/4` strictly held out, zero Träumerei leakage) |
| `checkpoints/piano-huang/` | Single pianist V3 specialist trained solely on Huang (`Liszt`, `Beethoven`, `Chopin`, `Schubert`, `Haydn`, `Bach`; beats base on held out `Beethoven/Piano_Sonatas/26-2`) |
| `checkpoints/piano-concert/` | V2 7 channel `Timestral-5M` checkpoint trained on 174 expressive Romantic ASAP performances across 79 works with style conditioning, hand asynchrony, and continuous `CC64` half pedaling (`model.safetensors`, config, training report) |
| `checkpoints/piano-romantic/` | Earlier synthetic piano fine tuned `Timestral-5M` checkpoint (`model.safetensors`, config, training report) |
| `checkpoints/trumpet-aubier/` | Selectively frozen trumpet checkpoint adapted from `piano-romantic` on Charlier Study No. 2 (`model.safetensors`, config, training report) |
| `examples/` | Score fixtures for Satie Gymnopédie No. 1, Schumann Träumerei (Op. 15 No. 7), Bach BWV 846, polyphonic piano, and expressive trumpet |
| `data/trumpet_charlier2/` | Derived JSONL feature windows and normalization stats (`train.jsonl`, `val.jsonl`, `stats.json`), no raw copyrighted audio |
| `results/` | Evaluation JSONs (`concert_piano_eval.json`, `trumpet_timestral_eval.json`, `demo_data.json`, `trumpet_demo_data.json`) |
| `scripts/` | ASAP V1/V2 training & eval (`train_concert_piano_v2.py`, `train_concert_piano_timestral.py`), physical piano synth & reverb (`piano_synth.py`, `piano_reverb.py`), demo export (`export_trumpet_demo.py`), video rendering (`render_mistral_progression_video.py`, `render_traumerei_comparison_video.py`, `render_satie_comparison_video.py`, `render_piano_comparison_video.py`), and local server (`demo_server.py`) |
| `demo/` | Interactive studio (`trumpet_synth_demo.html`), legacy `timestral_ab_demo.html`, MIDI comparisons (`demo/midi/`), MP3 previews (`demo/audio/`), and comparison videos (`demo/video/`) |
| `docs/` | Research notes (`RESEARCH_NOTES.md`) and README visual assets (`docs/assets/`) |

## 📊 Checkpoints & benchmarks

### V4 16th note piece centered touch specialists (`checkpoints/piano-touch-*`)

Built after noticing that V3's biggest audible shift came from `CC64` pedal depth while keystroke velocity moved under `1` unit (`0.17` between Yarden and Huang). V4 trains each specialist **directly from `mistralai/Timestral-5M`** on a **16th note grid (`step=0.25`)** with **shared piece centered dual voice velocities**, **no velocity/articulation smoothing**, and **empirical `touch_prior.json` opening seeds** (`context_anchor=0.08`, direct voicing authority in `sheet2midi` commit `3a1649f`).

**Held out 16th note benchmark** (balanced pinball loss, lower is better):

| Specialist | Train / Val | Best Epoch | Zero shot 5M | V4 Specialist | Delta |
| --- | :---: | :---: | ---: | ---: | ---: |
| `piano-touch-baroque` | 2400 / 71 | 3 | `0.16185` | **`0.15508`** | **`-0.00677`** |
| `piano-touch-romantic` | 2400 / 120 | 2 | `0.17617` | **`0.17212`** | **`-0.00405`** |
| `piano-touch-impressionist` | 2400 / 84 | 2 | `0.19448` | **`0.18744`** | **`-0.00704`** |
| `piano-touch-yarden` | 974 / 24 | 3 | `0.19639` | **`0.19496`** | **`-0.00143`** |
| `piano-touch-huang` | 1496 / 16 | 2 | `0.19451` | `0.19615` | `+0.00164` |

**Same Pedal Keystroke & Agogic Delay Proof** (100% identical deterministic `CC64` pedal, `curve_agogic_delay=1.0`, `0` inversions, `0.00ms` unintended chord spread):

| Comparison (identical pedal) | V3 `mean\|d_vel\|` | **V4.1 `mean\|d_vel\|`** | **V4.1 `mean\|d_dur\|`** | **V4.1 `mean\|d_on\|` (p90)** |
| --- | ---: | ---: | ---: | ---: |
| Bach BWV 846: `baroque` vs `romantic` | `0.95` | **`3.12` (max `10`)** | `41.3 ms` | **`42.6 ms` (`65.4 ms`)** |
| Satie: `baroque` vs `impressionist` | `2.05` | **`3.86` (max `9`)** | **`220.3 ms`** | **`235.4 ms` (`367.3 ms`)** |
| Träumerei: `baroque` vs `yarden` | N/A | **`3.22` (max `11`)** | **`78.1 ms`** | **`265.7 ms` (`460.4 ms`)** |
| Träumerei: `yarden` vs `huang` | `0.17` | **`2.39` (max `10`, 14x)** | **`85.9 ms` (29x)** | **`237.9 ms` (`345.2 ms`)** |

**Individual IOI swing (`p90_ioi`)** stays poised in Baroque and expands dramatically in Romantic and Impressionist: Bach **`7.4 ms` vs `27.9 ms` (`3.8x`)**, Träumerei **`23.9 ms` (`baroque`) vs `73.3 ms` (`yarden`, `3.1x`) vs `54.8 ms` (`huang`)**, and Satie **`29.0 ms` (`baroque`) vs `83.4 ms` (`impressionist`, `2.9x`)**. On Satie with identical pedal, `piano-touch-baroque` projects a bright solo melody (**`+3.18`** voicing gap) while `piano-touch-impressionist` melts into a true Debussy/Ravel watercolor blend (**`-0.76`** voicing gap).

* **Video**: [demo/video/mistral_same_pedal_touch_showcase.mp4](demo/video/mistral_same_pedal_touch_showcase.mp4)
* **Bach Same Pedal**: [Baroque](demo/audio/bach_touch_baroque_samepedal.mp3) · [Romantic](demo/audio/bach_touch_romantic_samepedal.mp3)
* **Träumerei Same Pedal**: [Baroque](demo/audio/traumerei_touch_baroque_samepedal.mp3) · [Romantic](demo/audio/traumerei_touch_romantic_samepedal.mp3) · [Yarden](demo/audio/traumerei_touch_yarden_samepedal.mp3) · [Huang](demo/audio/traumerei_touch_huang_samepedal.mp3)
* **Satie Same Pedal**: [Baroque](demo/audio/satie_touch_baroque_samepedal.mp3) · [Impressionist](demo/audio/satie_touch_impressionist_samepedal.mp3)
* **Evaluation JSON**: [results/touch_v4_eval.json](results/touch_v4_eval.json)

### V3 4 era genre specialists & single pianist models

Real ASAP Disklavier ground truth separates the 4 historical eras unmistakably (`1,992/1,992` files aligned, zero download errors, zero validation skips):

| Era | Train performances (works) | Mean match | Rubato `ioi_std` | Mean `cc64` pedal |
| --- | ---: | ---: | ---: | ---: |
| Baroque | 133 (56) | `97.6%` | `0.0537` | **`0.1942`** |
| Classical | 157 (65) | `94.8%` | `0.0787` | **`0.3945`** |
| Romantic | 208 (70) | `90.3%` | `0.1047` | **`0.6648`** |
| Impressionist | 30 (7) | `75.5%` | `0.1280` | **`0.7519`** |

**4x4 Genre specialist cross matrix** (held out balanced pinball loss, lower is better):

| Checkpoint | Baroque (38) | Classical (16) | Romantic (120) | Impressionist (58) |
| --- | ---: | ---: | ---: | ---: |
| `v3_multigenre_base` | `0.11450` | `0.12662` | `0.14142` | `0.14257` |
| `piano-era-baroque` | **`0.11424`** | `0.12744` | `0.14180` | `0.14210` |
| `piano-era-classical` | `0.11383` | `0.12830` | `0.14290` | `0.14359` |
| `piano-era-romantic` | `0.11544` | `0.12643` | `0.14183` | `0.14345` |
| `piano-era-impressionist` | `0.11688` | `0.13141` | `0.14412` | `0.14443` |

**3x3 Single pianist cross matrix** (held out balanced pinball loss, lower is better):

| Checkpoint | Yarden held out (`Kreisleriana/4`) | Huang held out (`Beethoven 26.2`) | General 4 era val (`232`) |
| --- | ---: | ---: | ---: |
| `v3_multigenre_base` | `0.15804` | `0.13473` | `0.13628` |
| `piano-yarden` | `0.15808` | **`0.13206`** | `0.13575` |
| `piano-huang` | `0.15856` | `0.13287` | **`0.13573`** |

**Showcase audio previews & video** (every new demo MIDI verified at **`0.00ms`** unintended chord spread):

* **Video**: [demo/video/mistral_genre_and_pianist_showcase.mp4](demo/video/mistral_genre_and_pianist_showcase.mp4)
* **Bach BWV 846**: [Baroque specialist](demo/audio/bach_bwv846_era_baroque.mp3) (`cc64` mean `14.9`) · [Romantic swap](demo/audio/bach_bwv846_era_romantic_swap.mp3) (`cc64` mean `66.1`)
* **Schumann Träumerei**: [Single pianist Yarden](demo/audio/traumerei_yarden.mp3) · [Single pianist Huang](demo/audio/traumerei_huang.mp3) · [Baroque swap](demo/audio/traumerei_era_baroque_swap.mp3)
* **Satie Gymnopédie No. 1**: [Impressionist specialist](demo/audio/satie_era_impressionist.mp3) (`cc64` mean `81.1`) · [Baroque swap](demo/audio/satie_era_baroque_swap.mp3) (`cc64` mean `13.3`) · [Single pianist Yarden](demo/audio/satie_yarden.mp3)

See [results/genre_and_pianist_v3_eval.json](results/genre_and_pianist_v3_eval.json) for full metrics including the identical context behavioral probe and shared model covariate ablation.

### Real concert pianist fine tuning V2 (`checkpoints/piano-concert`)

Fine tuned from `mistralai/Timestral-5M` (`context=96, horizon=32`, 22 continuous + 4 categorical covariates) on **79 works / 174 most expressive Romantic performances** (`4,000` balanced windows, ranked from a `385` performance / `142` work [ASAP](https://github.com/fosfrancesco/asap-dataset) corpus with `91.4%` mean alignment rate and `100%` real `CC64` pedal data). Uses calibrated pinball loss (`std_weight=0.04`, `slope_weight=0.06`, `smooth_weight=0.12`). Evaluated identically on **6 strictly held out unseen pieces / 17 performances** (`263` windows, `8,416` samples per channel: Schumann *Arabeske*, Chopin *Berceuse*, Ravel *Pavane*, Rachmaninoff *Op. 23 No. 4*, Schubert *D. 664 ii*, Beethoven *Op. 81a ii*):

| Metric / Channel | Zero shot 5M | V2 Full Cal (`std=0.0`) | V2 Romantic Winner (`std=0.04`) |
| --- | --- | --- | --- |
| Balanced pinball loss | `0.14647` | **`0.14098`** | `0.14205` |
| `q10` to `q90` coverage | `0.8195` | `0.7709` | **`0.7757`** |
| `log_ioi_ratio` (rubato) r / `std_ratio` | `0.3586` / `0.577` | `0.4025` / `0.467` | **`0.4197`** / **`0.597`** |
| `onset_micro_offset` r / `std_ratio` | `0.5643` / `0.609` | `0.5687` / `0.513` | **`0.5706`** / **`0.663`** |
| `velocity_residual` (melody) r / `std_ratio` | `0.2666` / `0.517` | `0.3605` / `0.479` | **`0.3693`** / **`0.626`** |
| `articulation_ratio` r / `std_ratio` | `0.5010` / `0.790` | **`0.5211`** / `0.736` | `0.5083` / **`0.755`** |
| `accomp_velocity_residual` r / `std_ratio` | `0.2824` / `0.474` | `0.3831` / `0.428` | **`0.4214`** / **`0.572`** |
| `hand_asynchrony` r / `std_ratio` | `0.6888` / `0.876` | **`0.6949`** / `0.810` | `0.6738` / **`0.838`** |
| `cc64_pedal_depth` r / `std_ratio` | `0.4903` / `0.653` | **`0.4988`** / `0.555` | `0.4912` / **`0.644`** |

Both calibrated V2 models beat zero shot `Timestral-5M` decisively. `V2 Romantic Winner` leads on rubato (`+17%`), melody velocity (`+39%`), accompaniment velocity (`+49%`), micro timing, and expressive `std_ratio` across all 7 channels, while also enabling real hand asynchrony and continuous half pedaling. See [results/concert_piano_eval.json](results/concert_piano_eval.json) for full metrics including the Iteration 1 heavy variance loss ablation.

### Synthetic piano fine tuning (`checkpoints/piano-romantic`)

| Metric | Value |
| --- | --- |
| Base model | `mistralai/Timestral-5M` |
| Train / validation windows | 2,460 / 708 |
| Epochs run (best epoch) | 5 (best at epoch 2) |
| Initial validation loss | `0.06462` |
| Best validation loss | `0.04753` (26.4% reduction) |

### Trumpet fine tuning (`checkpoints/trumpet-aubier`)

Adapted from `checkpoints/piano-romantic` with selective freezing (`1,936,512` trainable of `5,208,960` total parameters) on Charlier Study No. 2 bars 17 through 75 (`148` train windows, `6` validation windows), evaluated on unseen bars 1 through 16:

| Channel (rolling bars 1 through 16) | Zero shot 5M MAE / r | Piano FT MAE / r | Trumpet FT MAE / r |
| --- | --- | --- | --- |
| `log_ioi_ratio` | `0.10636` / `0.3017` | `0.10711` / `0.2821` | `0.10712` / `0.2847` |
| `onset_micro_offset` | `0.01312` / `0.1397` | `0.01261` / `0.1081` | `0.01262` / `0.1062` |
| `velocity_residual` | `0.64174` / `0.0305` | `0.63825` / `0.1441` | `0.63653` / `0.1390` |
| `articulation_ratio` | `0.07787` / `-0.1784` | `0.07601` / `-0.1452` | `0.07603` / `-0.1470` |
| `cc11_envelope_residual` | `1.01951` / `0.0448` | `1.01754` / `0.2570` | `1.01626` / `0.2547` |

Both fine tuned checkpoints substantially improve phrase expression (`cc11_envelope_residual`) and dynamic (`velocity_residual`) correlation over zero shot `Timestral-5M` on unseen bars 1 through 16, and the trumpet checkpoint achieves the lowest rolling MAE on `velocity_residual` and `cc11_envelope_residual`. See [results/trumpet_timestral_eval.json](results/trumpet_timestral_eval.json) for full per channel metrics.

## 🔬 Research notes

See [docs/RESEARCH_NOTES.md](docs/RESEARCH_NOTES.md) for detailed findings, evaluation caveats, Satie listening takeaways, and proposed next experiments.

---

<p align="center">
  Built alongside <a href="https://github.com/GabrielRw/sheet2midi">sheet2midi</a> and <a href="https://trumpetrank.com">TrumpetRank</a>, open sourced under the <a href="LICENSE">MIT License</a>.
</p>

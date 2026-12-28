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

<p align="center"><sub>Strictly controlled Satie Gymnopédie No. 1 preview (bars 3 to 9, Yamaha C5 Salamander Grand Piano): identical syncopated <code>CC64</code> pedaling, with polyphonic top voice tracking feeding the fine tuned <code>Timestral-5M</code> romantic model.</sub></p>

---

### 📰 What's new

* **Real concert pianist checkpoint (`checkpoints/piano-concert`)** · Fine tuned `Timestral-5M` from scratch on 59 real concert pianist MIDI performances across 27 works from the [ASAP dataset](https://github.com/fosfrancesco/asap-dataset) (Schubert, Chopin, Schumann, Rachmaninoff, Debussy, Ravel, Liszt, Mozart, Beethoven). On 6 strictly held out unseen pieces (`411` windows), it beats both zero shot `Timestral-5M` and the synthetic `piano-romantic` checkpoint across rubato (`r=0.4369` vs `0.2956` / `0.2556`), micro timing (`r=0.5985`), and dynamics (`r=0.4285`).
* **Gaussian phrase rubato smoothing & piano voicing fixes** · Smoothed `TempoMap` rubato with a 4 step Gaussian phrase filter (`sheet2midi` commit `740507a`), widened simultaneous unison deduplication to `24` ticks for rolled chords (`b9e2eb7`), added always on polyphonic chord voicing, and relaxed unanchored crescendo hairpins (`c3758b2`).
* **Schumann Träumerei showcase (Op. 15 No. 7)** · Added the DCMLab Romantic Piano Corpus MusicXML score (`examples/schumann_traumerei.musicxml`), fixed grand staff dynamic inheritance, wired Träumerei and `Concert Pianist (ASAP)` into the interactive A/B Studio, and rendered a controlled 3 variant Salamander comparison video and MP3 previews.

## ✨ Highlights

* 🎹 **Five continuous expression channels.** Predicts `log_ioi_ratio` (rubato), `onset_micro_offset` (micro timing), `velocity_residual` (dynamic shaping), `articulation_ratio` (legato to detached duration), and `cc11_envelope_residual` (phrase breath envelope) relative to the written score.
* 🎼 **Polyphonic top voice awareness.** Groups simultaneous piano onsets and tracks the highest sounding pitch so melody contour, leaps, and harmonic tension stay smooth across grand staff textures.
* 🎺 **Three fine tuned checkpoints.** Ships `checkpoints/piano-concert` (trained on real ASAP concert pianists), `checkpoints/piano-romantic` (synthetic baseline), and `checkpoints/trumpet-aubier` (20 MB `model.safetensors` each), ready to load directly on CPU without raw copyrighted audio.
* 🎧 **Controlled A/B listening tests.** Enforces identical deterministic rules (syncopated `CC64` pedaling, sample bank, and mastering chain) between baseline and Timestral outputs so audible differences reflect the model alone.
* 🎛️ **Interactive browser studio.** Switch live between Satie Gymnopédie No. 1, Bach BWV 846, polyphonic piano, Charlier Study No. 2, and every Timestral variant with synced velocity and `CC11` visualization.
* 🔬 **Honest research notes.** Documents both what worked (rolling window anchoring, meter aware covariates, top voice tracking) and what did not (aggressive beat level quantile amplification sounded jittery and random on Satie).

## 🎹 Satie Gymnopédie No. 1 showcase

Full 16 bar comparison (3/4 meter, 74 BPM, 83 notes, rendered with Yamaha C5 Salamander Grand Piano and identical syncopated `CC64` pedaling across both variants):

| Metric (16 bars) | Without Timestral | Synthetic FT | Concert Pianist FT |
| --- | --- | --- | --- |
| Velocity range (unique) | 27 to 70 (24) | 28 to 77 (40) | 28 to 80 (37) |
| Velocity spread (std) | `12.06` | `13.91` | `14.11` |
| Melody vs accompaniment | `+13.0` | `+15.1` | `+16.2` |
| Tempo breathing (BPM) | `74.0` (fixed) | `74.0` (fixed) | `71.5` to `75.5` |
| Total duration | `38.92s` | `39.02s` | `39.11s` |
| CC64 sustain pedal | 32 events (identical) | 32 events (identical) | 32 events (identical) |
| CC11 expression events | 132 | 144 | 144 |

Listening highlights:

* Transparent left hand waltz chords cushioned beneath a singing right hand melody (`+16.2` melody vs accompaniment separation with `Concert Pianist FT`).
* Gentle, unhurried phrase breathing (`71.5` to `75.5` BPM) trained on real concert pianists with zero beat jitter.
* Smooth melodic arch across bars 5 to 9 with zero jarring accents.

Watch, listen, and inspect the Satie assets:

* **Comparison video**: [demo/video/satie_gymnopedie1_comparison.mp4](demo/video/satie_gymnopedie1_comparison.mp4) (bars 3 to 9)
* **Audio previews**: [demo/audio/satie_without_timestral.mp3](demo/audio/satie_without_timestral.mp3) · [demo/audio/satie_finetuned_romantic.mp3](demo/audio/satie_finetuned_romantic.mp3) · [demo/audio/satie_finetuned_concert.mp3](demo/audio/satie_finetuned_concert.mp3)
* **Score & MIDIs**: [examples/satie_gymnopedie_1.json](examples/satie_gymnopedie_1.json) · `demo/midi/satie_gym1_*.mid`

## 🌙 Schumann Träumerei (Op. 15 No. 7)

Full piece comparison (Kinderszenen Op. 15 No. 7, 4/4 meter, 64 BPM, 468 notes, completely unseen by every model, rendered with Yamaha C5 Salamander Grand Piano and identical chord voicing and syncopated `CC64` pedaling across all three variants):

| Metric (full piece) | Without Timestral | Synthetic FT | Concert Pianist FT |
| --- | --- | --- | --- |
| Velocity range (unique) | 31 to 75 (37) | 34 to 82 (47) | 35 to 82 (45) |
| Velocity spread (std) | `10.19` | `10.52` | `11.00` |
| Melody vs accompaniment | `+9.0` | `+10.4` | `+12.3` |
| Onset timing shift (max abs) | `0.0ms` | `17.7ms` | `97.7ms` |
| Total duration | `140.28s` | `140.56s` | `140.63s` |
| CC64 sustain pedal | 102 events (identical) | 102 events (identical) | 102 events (identical) |
| CC11 expression events | 609 | 683 | 665 |

Testing Träumerei uncovered and fixed four causes of heavy beginner like chords in `sheet2midi` (`performance.py` and `dynamics.py`): grand staff dynamic inheritance, simultaneous unison pitch deduplication (`<= 24` ticks for rolled chords), always on polyphonic chord voicing across both baseline and Timestral, and relaxing unanchored `cresc` hairpins back toward `p`. Adding Gaussian phrase smoothed rubato from `checkpoints/piano-concert` lifts melody vs accompaniment separation to `+12.3` and breathes gently through the ascending F major arpeggio and bar 5 repeat without jitter or rushing (`140.63s` vs `140.28s` baseline).

Watch, listen, and inspect the Träumerei assets:

* **Comparison video**: [demo/video/schumann_traumerei_comparison.mp4](demo/video/schumann_traumerei_comparison.mp4) (3 variant comparison, pickup and bars 1 to 8)
* **Audio previews**: [demo/audio/traumerei_without_timestral.mp3](demo/audio/traumerei_without_timestral.mp3) · [demo/audio/traumerei_finetuned_romantic.mp3](demo/audio/traumerei_finetuned_romantic.mp3) · [demo/audio/traumerei_finetuned_concert.mp3](demo/audio/traumerei_finetuned_concert.mp3)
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
| `checkpoints/piano-concert/` | Fine tuned `Timestral-5M` checkpoint trained on 59 real ASAP concert pianist MIDI performances across 27 works (`model.safetensors`, config, training report) |
| `checkpoints/piano-romantic/` | Earlier synthetic piano fine tuned `Timestral-5M` checkpoint (`model.safetensors`, config, training report) |
| `checkpoints/trumpet-aubier/` | Selectively frozen trumpet checkpoint adapted from `piano-romantic` on Charlier Study No. 2 (`model.safetensors`, config, training report) |
| `examples/` | Score fixtures for Satie Gymnopédie No. 1, Schumann Träumerei (Op. 15 No. 7), Bach BWV 846, polyphonic piano, and expressive trumpet |
| `data/trumpet_charlier2/` | Derived JSONL feature windows and normalization stats (`train.jsonl`, `val.jsonl`, `stats.json`), no raw copyrighted audio |
| `results/` | Evaluation JSONs (`concert_piano_eval.json`, `trumpet_timestral_eval.json`, `demo_data.json`, `trumpet_demo_data.json`) |
| `scripts/` | ASAP training & eval (`train_concert_piano_timestral.py`), demo export (`export_trumpet_demo.py`), video rendering (`render_traumerei_comparison_video.py`, `render_satie_comparison_video.py`, `render_piano_comparison_video.py`), and local server (`demo_server.py`) |
| `demo/` | Interactive studio (`trumpet_synth_demo.html`), legacy `timestral_ab_demo.html`, MIDI comparisons (`demo/midi/`), MP3 previews (`demo/audio/`), and comparison videos (`demo/video/`) |
| `docs/` | Research notes (`RESEARCH_NOTES.md`) and README visual assets (`docs/assets/`) |

## 📊 Checkpoints & benchmarks

### Real concert pianist fine tuning (`checkpoints/piano-concert`)

Fine tuned from `mistralai/Timestral-5M` on **27 works / 59 real concert pianist MIDI performances** (`2,061` windows, mean alignment rate `0.8601`) from the [ASAP dataset](https://github.com/fosfrancesco/asap-dataset) (Schubert, Chopin, Schumann, Rachmaninoff, Debussy, Ravel, Liszt, Mozart, Beethoven). Evaluated identically (`symmetric_averaging=False`, `clip_nonnegative=False`) on **6 strictly held out unseen pieces / 15 performances** (`411` windows, `9,864` samples per channel: Schumann *Arabeske*, Chopin *Berceuse*, Ravel *Pavane*, Rachmaninoff *Op. 23 No. 4*, Schubert *D. 664 ii*, Beethoven *Op. 81a ii*):

| Metric / Channel | Zero shot 5M | Synthetic FT (`piano-romantic`) | Concert Pianist FT (`piano-concert`) |
| --- | --- | --- | --- |
| Balanced pinball loss | `0.12969` | `0.13124` | **`0.12011`** |
| Raw pinball loss | `0.04467` | `0.04477` | **`0.04155`** |
| `q10` to `q90` coverage | `0.8212` | `0.7459` | **`0.7645`** |
| `log_ioi_ratio` (rubato) MAE / r | `0.07075` / `0.2956` | `0.07333` / `0.2556` | **`0.06430`** / **`0.4369`** |
| `onset_micro_offset` MAE / r | `0.01579` / `0.5635` | `0.01618` / `0.5338` | **`0.01544`** / **`0.5985`** |
| `velocity_residual` MAE / r | `0.32632` / `0.3880` | `0.32788` / `0.3976` | **`0.31209`** / **`0.4285`** |
| `articulation_ratio` MAE / r | `0.10044` / `0.5201` | `0.10324` / `0.5024` | **`0.09878`** / `0.5183` |

Real concert pianist training substantially outperforms both zero shot `Timestral-5M` and the synthetic checkpoint across rubato, micro timing, and dynamic shaping (`+48%` rubato correlation over zero shot, `+71%` over synthetic). See [results/concert_piano_eval.json](results/concert_piano_eval.json) for full metrics.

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

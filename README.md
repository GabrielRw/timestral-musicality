# timestral-musicality

Research repository for expressive musicality experiments built on `mistralai/Timestral-5M`.

The core idea is to repurpose a compact 5M parameter time series forecaster (`Timestral-5M`) as a phrase aware musical expression predictor over five continuous performance channels:

1. `log_ioi_ratio` (local rubato and timing elasticity)
2. `onset_micro_offset` (micro timing placement around the beat grid)
3. `velocity_residual` (note level dynamic shaping)
4. `articulation_ratio` (legato to detached duration ratio)
5. `cc11_envelope_residual` (continuous phrase expression and breath envelope)

## What Is Included

* `src/timestral_musicality/`: core inference (`timestral_curves.py`), dataset preparation (`dataset.py`), piano fine tuning (`finetune_piano.py`), and trumpet fine tuning (`finetune_trumpet.py`).
* `examples/`: committed score fixtures for Satie Gymnopedie No. 1 (`satie_gymnopedie_1.json`), Bach Prelude in C BWV 846 (`bach_prelude_c_bwv846.json`), polyphonic piano (`piano_polyphonic.musicxml`), and expressive trumpet (`solo_trumpet_expressive.json`).
* `checkpoints/piano-romantic/`: fine tuned `Timestral-5M` checkpoint trained on classical and romantic piano performance windows (20 MB `model.safetensors`, config, and training report).
* `checkpoints/trumpet-aubier/`: fine tuned `Timestral-5M` checkpoint adapted from the piano checkpoint using selective freezing (last two transformer blocks plus prediction head) on Charlier Study No. 2 bars 17 through 75 (20 MB `model.safetensors`, config, and training report).
* `data/trumpet_charlier2/`: derived JSONL feature windows and normalization stats (`train.jsonl`, `val.jsonl`, `stats.json`). No copyrighted raw audio is committed.
* `results/`: evaluation JSONs including `trumpet_timestral_eval.json`, `demo_data.json`, and `trumpet_demo_data.json`.
* `scripts/`: benchmarking, demo export (`export_trumpet_demo.py`), comparison video rendering (`render_satie_comparison_video.py`, `render_piano_comparison_video.py`), and local demo server (`demo_server.py`).
* `demo/`: interactive A/B Studio (`trumpet_synth_demo.html`) with Satie, Bach, polyphonic piano, Charlier Study No. 2, and expressive trumpet tabs (plus WebAudio piano fallback when local Salamander samples are absent), legacy `timestral_ab_demo.html`, generated MIDI comparisons (`demo/midi/`), MP3 previews (`demo/audio/`), and MP4 comparison videos (`demo/video/`).
* `docs/RESEARCH_NOTES.md`: findings, honest evaluation caveats, Satie musicality experiments, and next experiments for continuing this work.

## Key Results

### Satie Gymnopedie No. 1 (Piano Musicality and Expressive Amplification)

Full 16 bar comparison (3/4, 74 BPM, 83 notes, rendered with Yamaha C5 Salamander Grand Piano and identical syncopated CC64 pedaling across all variants):

| Metric (16 bars) | Without Timestral | Fine Tuned Romantic | Fine Tuned Expressive |
| --- | --- | --- | --- |
| Velocity range (unique) | 38 to 66 (9) | 34 to 74 (28) | 22 to 80 (34) |
| Velocity spread (std) | `10.90` | `13.15` | `16.92` |
| Melody vs accompaniment | `+4.5` | `+6.6` | `+16.3` |
| Tempo breathing (BPM) | `74.0` (fixed) | `74.0` (fixed) | `66.8` to `86.3` (82 events) |
| Total duration | `38.92s` | `39.02s` | `39.22s` |
| CC64 sustain pedal | 32 events (identical) | 32 events (identical) | 32 events (identical) |
| CC11 expression events | 132 | 144 | 125 |

Five targeted musicality upgrades power the `finetuned_expressive` preset:

1. **Polyphonic top voice tracking**: `extract_rich_covariates()` tracks the highest sounding pitch per onset so left hand chords no longer inject sawtooth jumps into melodic pitch, interval, and harmonic tension covariates.
2. **Deterministic quantile envelope expansion**: `quantile_boost` expands Timestral `q50` phrase deviations into its own predicted `q10` to `q90` uncertainty band instead of collapsing toward flat medians, with optional subtle AR(1) micro variation.
3. **Zero mean tempo preserving rubato**: `tempo_rubato_multipliers()` removes the global mean of `log_ioi_ratio` before scaling tempo (widened to 0.82 to 1.18 with finer 0.35 BPM emission), keeping total duration within 0.3 seconds of written tempo on Satie instead of rushing.
4. **Earlier rolling inference start**: `init_context` allows rolling Timestral inference to begin after 12 steps (bar 2) instead of waiting 32 steps (bar 5).
5. **Grand staff melody weighting**: in expressive grand staff piano mode, Timestral velocity residuals weight 1.20x onto the right hand melody staff and 0.50x onto the left hand accompaniment staff.

Listen and watch the Satie comparison:

* Video: [satie_gymnopedie1_comparison.mp4](demo/video/satie_gymnopedie1_comparison.mp4) (3 variant comparison, bars 3 to 9)
* Audio previews: [satie_without_timestral.mp3](demo/audio/satie_without_timestral.mp3), [satie_finetuned_romantic.mp3](demo/audio/satie_finetuned_romantic.mp3), [satie_finetuned_expressive.mp3](demo/audio/satie_finetuned_expressive.mp3)
* MIDIs: `demo/midi/satie_gym1_*.mid`

Run the interactive A/B Studio locally:

```bash
python3 scripts/demo_server.py
```

Then open `http://127.0.0.1:8765/demo.html` to switch live between Satie, Bach, polyphonic piano, Charlier Study No. 2, and every Timestral variant.

### Piano Fine Tuning (`checkpoints/piano-romantic`)

| Metric | Value |
| --- | --- |
| Base model | `mistralai/Timestral-5M` |
| Train / validation windows | 2,460 / 708 |
| Epochs run (best epoch) | 5 (best at epoch 2) |
| Initial validation loss | `0.06462` |
| Best validation loss | `0.04753` (26.4% reduction) |

### Trumpet Fine Tuning (`checkpoints/trumpet-aubier`)

Adapted from `checkpoints/piano-romantic` with selective freezing (`1,936,512` trainable of `5,208,960` total parameters) on Charlier Study No. 2 bars 17 through 75 (`148` train windows, `6` validation windows), evaluated on unseen bars 1 through 16:

| Channel (rolling bars 1 through 16) | Zero shot 5M MAE / r | Piano FT MAE / r | Trumpet FT MAE / r |
| --- | --- | --- | --- |
| `log_ioi_ratio` | `0.10636` / `0.3017` | `0.10711` / `0.2821` | `0.10712` / `0.2847` |
| `onset_micro_offset` | `0.01312` / `0.1397` | `0.01261` / `0.1081` | `0.01262` / `0.1062` |
| `velocity_residual` | `0.64174` / `0.0305` | `0.63825` / `0.1441` | `0.63653` / `0.1390` |
| `articulation_ratio` | `0.07787` / `-0.1784` | `0.07601` / `-0.1452` | `0.07603` / `-0.1470` |
| `cc11_envelope_residual` | `1.01951` / `0.0448` | `1.01754` / `0.2570` | `1.01626` / `0.2547` |

Both fine tuned checkpoints substantially improve phrase expression (`cc11_envelope_residual`) and dynamic (`velocity_residual`) correlation over zero shot `Timestral-5M` on unseen bars 1 through 16, and the trumpet checkpoint achieves the lowest rolling MAE on `velocity_residual` and `cc11_envelope_residual`. See `results/trumpet_timestral_eval.json` for full per channel metrics.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

To inspect existing evaluation metrics without downloading reference audio:

```bash
python3 -c "import json; print(json.dumps(json.load(open('results/trumpet_timestral_eval.json'))['rolling_bars1_16'], indent=2))"
```

To run scripts that reference sibling projects (`sheet2midi`, `TrompetBox`) or local audio files, pass paths via environment variables:

```bash
export SHEET2MIDI_DIR=/path/to/sheet2midi
export TROMPETBOX_DIR=/path/to/TrompetBox
export REFERENCE_TRUMPET_AUDIO=/path/to/reference.mp3
```

## License

MIT (see `LICENSE`).

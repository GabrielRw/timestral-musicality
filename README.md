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
* `checkpoints/piano-romantic/`: fine tuned `Timestral-5M` checkpoint trained on classical and romantic piano performance windows (20 MB `model.safetensors`, config, and training report).
* `checkpoints/trumpet-aubier/`: fine tuned `Timestral-5M` checkpoint adapted from the piano checkpoint using selective freezing (last two transformer blocks plus prediction head) on Charlier Study No. 2 bars 17 through 75 (20 MB `model.safetensors`, config, and training report).
* `data/trumpet_charlier2/`: derived JSONL feature windows and normalization stats (`train.jsonl`, `val.jsonl`, `stats.json`). No copyrighted raw audio is committed.
* `results/`: evaluation JSONs including `trumpet_timestral_eval.json`, `demo_data.json`, and `trumpet_demo_data.json`.
* `scripts/`: benchmarking, demo export, comparison video rendering, and local demo server scripts.
* `demo/`: interactive browser demo (`timestral_ab_demo.html`), generated MIDI comparisons, MP3 previews, and MP4 side by side comparison videos for Bach BWV 846 and Satie Gymnopedie No. 1.
* `docs/RESEARCH_NOTES.md`: findings, honest evaluation caveats, and next experiments for continuing this work.

## Key Results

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

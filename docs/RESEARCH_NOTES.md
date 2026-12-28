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

## High Value Next Experiments

1. **Expand the trumpet corpus beyond one recording**: Align multiple public domain or user supplied recordings of distinct etudes (Charlier, Arban, Brandt, orchestral excerpts) so validation runs across completely unseen pieces and players rather than bars 1 through 16 of the same piece.
2. **Test variance preserving and directional losses**: Standard pinball loss pushes predictions toward conservative medians. Adding a phrase derivative (slope) term and local variance matching could improve `pred_std` and rubato phrasing realism.
3. **Condition on symbolic score structure**: Pass explicit musical covariates (pitch contour, leap size, slur flag, dynamic marking, phrase position, beat strength) alongside historical performance channels so the model does not have to infer phrase peaks purely from past dynamics.
4. **Evaluate pure model output with blinded listening tests**: Render baseline, zero shot `Timestral-5M`, piano fine tuned, and trumpet fine tuned MIDI through identical synth pipelines and run blinded A/B ratings plus Gemini audio comparisons.
5. **Browser deployment**: Export the 5M parameter model to ONNX or compact WebGPU/WASM inference so phrase curves can be generated client side in real time inside sheet music players.

## Reproducing Without Raw Audio

All derived Charlier Study No. 2 feature windows are committed under `data/trumpet_charlier2/` (`train.jsonl`, `val.jsonl`, `stats.json`), and both fine tuned checkpoints are committed under `checkpoints/`. You can run evaluation, loss experiments, and architecture ablations directly on the JSONL windows without needing the original MP3 file.

#!/usr/bin/env python3
"""
Fine-tune Timestral-5M on Eric Aubier's real trumpet recording (Charlier Study No. 2).

Strict leakage-free split:
  - Train: Bars 17..75 (quarters 48.0..225.0, steps 96..n_steps)
  - Val / Held-out audition: Bars 1..16 (quarters 0.0..48.0, steps 0..96)

Outputs inside scratch/demo/:
  - trumpet_dataset/train.jsonl, trumpet_dataset/val.jsonl, trumpet_dataset/stats.json
  - trumpet_timestral_ckpt/ (config.json, model.safetensors, training_report.json)
  - trumpet_timestral_eval.json (Zero-shot vs Piano-FT vs Trumpet-FT on unseen Bars 1..16)
  - charlier2_finetuned_trumpet.mid, trumpet_finetuned_trumpet.mid
  - Updates trumpet_demo_data.json with "finetuned_trumpet" variant (preserving existing variants)
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
from fractions import Fraction
from typing import Any

import numpy as np

import os
REPO_DIR = pathlib.Path(__file__).resolve().parents[2]
SHEET2MIDI_SRC = pathlib.Path(os.environ.get("SHEET2MIDI_SRC", str(REPO_DIR.parent / "sheet2midi" / "src")))
TROMPETBOX_DIR = pathlib.Path(os.environ.get("TROMPETBOX_DIR", str(REPO_DIR.parent / "TrompetBox")))
AUBIER_MP3 = pathlib.Path(os.environ.get("REFERENCE_TRUMPET_AUDIO", str(REPO_DIR / "local_audio" / "charlier2_reference.mp3")))
PIANO_FT_CKPT = REPO_DIR / "checkpoints" / "piano-romantic"
TRUMPET_DATASET_DIR = REPO_DIR / "data" / "trumpet_charlier2"
TRUMPET_CKPT_DIR = REPO_DIR / "checkpoints" / "trumpet-aubier"
EVAL_OUT = REPO_DIR / "results" / "trumpet_timestral_eval.json"
DEMO_DATA_JSON = DEMO_DIR / "trumpet_demo_data.json"

sys.path.insert(0, str(DEMO_DIR))
sys.path.insert(0, str(SHEET2MIDI_SRC))

import analyze_aubier_charlier2 as aa  # noqa: E402
from export_trumpet_demo import serialize_perf, slice_score_measures  # noqa: E402
from sheet2midi.ingest.trompetbox import import_charlier_js  # noqa: E402
from sheet2midi.midi.smf import parse_midi, verify_midi, write_midi  # noqa: E402
from sheet2midi.realize.dynamics import DynamicCurvePlanner  # noqa: E402
from sheet2midi.realize.performance import realize_score  # noqa: E402
from sheet2midi.realize.tempo import TempoMap  # noqa: E402
from sheet2midi.realize.timeline import build_play_notes, unroll_part_measures  # noqa: E402
from sheet2midi.realize.timestral_curves import (  # noqa: E402
    CHANNEL_BOUNDS,
    TARGET_CHANNEL_NAMES,
    extract_rich_covariates,
    generate_timestral_curves,
    load_timestral_forecaster,
)
from sheet2midi.schema import ScoreIR  # noqa: E402
from sheet2midi.train.finetune_timestral import (  # noqa: E402
    _eval_one_model,
    _forward_batch,
    _load_jsonl,
    _save_checkpoint,
    musical_pinball_smoothness_loss,
)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _smooth(vals: list[float], radius: int = 1) -> list[float]:
    if len(vals) < 3 or radius <= 0:
        return list(vals)
    out: list[float] = []
    for i in range(len(vals)):
        lo = max(0, i - radius)
        hi = min(len(vals), i + radius + 1)
        seg = [v for v in vals[lo:hi] if math.isfinite(v)]
        out.append(sum(seg) / len(seg) if seg else vals[i])
    return out


def _interp_grid(
    samples: list[tuple[float, float]], n_steps: int, step_f: float, default_val: float
) -> list[float]:
    if not samples:
        return [default_val] * n_steps
    ordered = sorted(samples, key=lambda x: x[0])
    out: list[float] = []
    idx = 0
    for i in range(n_steps):
        q = i * step_f
        while idx + 1 < len(ordered) and ordered[idx + 1][0] <= q:
            idx += 1
        if q <= ordered[0][0]:
            out.append(ordered[0][1])
        elif q >= ordered[-1][0]:
            out.append(ordered[-1][1])
        else:
            q0, v0 = ordered[idx]
            q1, v1 = ordered[idx + 1]
            span = max(1e-6, q1 - q0)
            out.append(v0 + (v1 - v0) * ((q - q0) / span))
    return out


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def extract_aubier_5ch_targets(
    score: ScoreIR,
    aligned: list[dict[str, Any]],
    feats: dict[str, np.ndarray],
    step_quarters: Fraction = Fraction(1, 2),
) -> tuple[list[list[float]], list[list[float]], list[list[float]], int, dict[str, Any]]:
    part = score.parts[0]
    unrolled = unroll_part_measures(part.measures)
    play_notes, slur_spans = build_play_notes(part, unrolled)
    dyn_planner = DynamicCurvePlanner(part, unrolled, default_dynamic="mf")
    tempo_map = TempoMap(score, unrolled)
    total_q = tempo_map.total_quarters

    # Exact Bar 17 boundary in quarters (Charlier #2 is 3/4 time -> Bar 17 starts at q=48)
    bar17_q = unrolled[16].global_start
    step_f = float(step_quarters)
    split_step = int(round(float(bar17_q) / step_f))

    if len(play_notes) != len(aligned):
        raise RuntimeError(f"Note count mismatch: play_notes={len(play_notes)} vs aligned={len(aligned)}")

    pitch_matches = sum(1 for pn, an in zip(play_notes, aligned) if int(pn.pitch.midi) == int(an["written_midi"]))
    if pitch_matches < len(play_notes) - 2:
        raise RuntimeError(f"Pitch alignment mismatch: only {pitch_matches}/{len(play_notes)} written pitches match")

    known_covs, cat_covs = extract_rich_covariates(
        play_notes,
        slur_spans,
        dyn_planner,
        tempo_map,
        total_q,
        instrument="trumpet_bb",
        style_id=1,
        step_quarters=step_quarters,
    )
    n_steps = len(known_covs[0])

    # Collect verified matched notes
    matched: list[dict[str, Any]] = []
    for i, (pn, an) in enumerate(zip(play_notes, aligned)):
        if not an.get("verified"):
            continue
        f0_i = int(an["f_start"])
        f1_i = int(an["f_end"])
        if f1_i <= f0_i + 1:
            continue
        pad = min(2, max(0, (f1_i - f0_i - 2) // 4))
        sl_rms = feats["rms_db"][f0_i + pad : f1_i - pad]
        sl_v = feats["voiced"][f0_i + pad : f1_i - pad]
        if len(sl_rms) == 0:
            continue
        body_rms_db = float(np.median(sl_rms[sl_v])) if np.any(sl_v) else float(np.median(sl_rms))
        if not math.isfinite(body_rms_db):
            continue
        on_q = float(pn.onset)
        dur_q = max(0.0625, float(pn.duration))
        nom_on_s = tempo_map.quarters_to_seconds(pn.onset)
        nom_dur_s = max(0.04, tempo_map.quarters_to_seconds(pn.onset + pn.duration) - nom_on_s)
        matched.append({
            "idx": i,
            "bar": int(an["bar"]),
            "q_on": on_q,
            "q_off": on_q + dur_q,
            "dur_q": dur_q,
            "nom_on_s": nom_on_s,
            "nom_dur_s": nom_dur_s,
            "t_on": float(an["t_start"]),
            "t_off": float(an["t_end"]),
            "dur_s": max(0.02, float(an["t_end"]) - float(an["t_start"])),
            "body_rms_db": body_rms_db,
            "dyn_level": float(dyn_planner.level_at(pn.onset)),
            "slurred": bool(an["slurred"]),
        })

    if len(matched) < 340:
        raise RuntimeError(f"Too few verified notes: {len(matched)}/{len(play_notes)} (expected >= 340)")

    # Global tempo scale factor (median real/nominal IOI ratio across clean consecutive pairs)
    ratios: list[float] = []
    for k in range(len(matched) - 1):
        a, b = matched[k], matched[k + 1]
        dq = b["q_on"] - a["q_on"]
        dt = b["t_on"] - a["t_on"]
        nom_dt = b["nom_on_s"] - a["nom_on_s"]
        if 0.05 < dq <= 4.0 and 0.03 < dt < 4.5 and nom_dt > 0.03:
            ratios.append(dt / nom_dt)
    global_scale = float(np.clip(np.median(ratios), 0.5, 2.2))

    # Local 12-bar (36-quarter) voiced median centering removes Bars 1..16 vs Bars 17..75 DC shift
    note_qs = np.asarray([m["q_on"] for m in matched], dtype=np.float64)
    note_rms = np.asarray([m["body_rms_db"] for m in matched], dtype=np.float64)

    def local_med_db(q_val: float) -> float:
        dists = np.abs(note_qs - q_val)
        in_win = dists <= 18.0
        if int(np.sum(in_win)) >= 6:
            return float(np.median(note_rms[in_win]))
        nearest_idx = np.argsort(dists)[: min(12, len(note_rms))]
        return float(np.median(note_rms[nearest_idx]))

    # Piece median RMS dB (logged for reference only)
    piece_rms_med = float(np.median(note_rms))

    # Channel 0: log_ioi_ratio
    ioi_samples: list[tuple[float, float]] = []
    for k in range(len(matched) - 1):
        a, b = matched[k], matched[k + 1]
        dq = b["q_on"] - a["q_on"]
        dt = b["t_on"] - a["t_on"]
        nom_dt = max(1e-4, (b["nom_on_s"] - a["nom_on_s"]) * global_scale)
        if 0.05 < dq <= 4.0 and dt > 0.02:
            lr = _clamp(math.log(dt / nom_dt), -0.16, 0.16)
            ioi_samples.append((a["q_on"], lr))

    # Channel 1: onset_micro_offset (5-note local median centered deviation in quarters)
    raw_dt_q: list[float] = []
    for m in matched:
        sec_per_q = max(0.15, (m["nom_dur_s"] / m["dur_q"]) * global_scale)
        raw_dt_q.append((m["t_on"] - m["nom_on_s"] * global_scale) / sec_per_q)
    micro_samples: list[tuple[float, float]] = []
    for k, m in enumerate(matched):
        lo = max(0, k - 2)
        hi = min(len(matched), k + 3)
        local_med = float(np.median(raw_dt_q[lo:hi]))
        micro_samples.append((m["q_on"], _clamp(raw_dt_q[k] - local_med, -0.05, 0.05)))

    # Channel 2: velocity_residual (centered on local 12-bar voiced median)
    vel_samples: list[tuple[float, float]] = []
    for m in matched:
        vel_samples.append((m["q_on"], _clamp((m["body_rms_db"] - local_med_db(m["q_on"])) / 5.5, -1.0, 1.0)))

    # Channel 3: articulation_ratio (actual voiced duration vs nominal scaled * 0.94)
    art_samples: list[tuple[float, float]] = []
    for m in matched:
        nom_d = max(0.04, m["nom_dur_s"] * global_scale * 0.94)
        art_samples.append((m["q_on"], _clamp(math.log(m["dur_s"] / nom_d), -0.25, 0.25)))

    # Channel 4: cc11_envelope_residual from continuous 100 Hz Aubier rms_db
    q_anchors: list[float] = []
    t_anchors: list[float] = []
    for m in matched:
        if not q_anchors or m["q_on"] > q_anchors[-1] + 1e-4:
            q_anchors.append(m["q_on"])
            t_anchors.append(m["t_on"])
        if m["q_off"] > q_anchors[-1] + 0.05 and m["t_off"] > t_anchors[-1] + 0.02:
            q_anchors.append(m["q_off"])
            t_anchors.append(m["t_off"])

    rms_db = feats["rms_db"]
    noise_floor = float(np.percentile(rms_db, 10))
    silence_db = noise_floor + 11.0
    cc_raw: list[float] = []
    for i in range(n_steps):
        q = i * step_f
        t_audio = float(np.interp(q, q_anchors, t_anchors))
        i0 = max(0, int(round((t_audio - 0.025) * 100.0)))
        i1 = min(len(rms_db), max(i0 + 1, int(round((t_audio + 0.025) * 100.0))))
        seg = rms_db[i0:i1]
        cur_db = float(np.mean(seg)) if len(seg) > 0 else noise_floor
        in_gap = False
        if cur_db < silence_db:
            g0 = max(0, int(round((t_audio - 0.14) * 100.0)))
            g1 = min(len(rms_db), int(round((t_audio + 0.14) * 100.0)))
            if len(rms_db[g0:g1]) > 0 and float(np.max(rms_db[g0:g1])) < silence_db + 2.0:
                in_gap = True
        if in_gap:
            cc_raw.append(-1.0)
        else:
            cc_raw.append(_clamp((cur_db - local_med_db(q)) / 5.5, -1.0, 1.0))

    ch0 = _smooth(_interp_grid(ioi_samples, n_steps, step_f, 0.0), radius=1)
    ch1 = _smooth(_interp_grid(micro_samples, n_steps, step_f, 0.0), radius=0)
    ch2 = _smooth(_interp_grid(vel_samples, n_steps, step_f, 0.0), radius=1)
    ch3 = _smooth(_interp_grid(art_samples, n_steps, step_f, 0.0), radius=1)
    ch4 = _smooth(cc_raw, radius=1)

    targets = [ch0, ch1, ch2, ch3, ch4]
    stats: dict[str, Any] = {
        "n_steps": n_steps,
        "bar17_quarter": float(bar17_q),
        "split_step": split_step,
        "matched_notes": len(matched),
        "total_notes": len(play_notes),
        "global_scale": round(global_scale, 4),
        "piece_rms_med_db": round(piece_rms_med, 2),
        "channels": {},
    }
    for ci, cname in enumerate(TARGET_CHANNEL_NAMES):
        tr = np.asarray(targets[ci][split_step:], dtype=np.float64)
        va = np.asarray(targets[ci][:split_step], dtype=np.float64)
        stats["channels"][cname] = {
            "train_mean": round(float(np.mean(tr)), 4),
            "train_min": round(float(np.min(tr)), 4),
            "train_max": round(float(np.max(tr)), 4),
            "train_std": round(float(np.std(tr)), 4),
            "val_mean": round(float(np.mean(va)), 4),
            "val_min": round(float(np.min(va)), 4),
            "val_max": round(float(np.max(va)), 4),
            "val_std": round(float(np.std(va)), 4),
            "nan_count": int(np.sum(~np.isfinite(targets[ci]))),
        }
    return targets, known_covs, cat_covs, split_step, stats


def finetune_trumpet_selective(
    dataset_dir: pathlib.Path,
    out_dir: pathlib.Path,
    base_model: pathlib.Path,
    *,
    epochs: int = 14,
    batch_size: int = 8,
    lr: float = 4e-5,
    weight_decay: float = 0.05,
    smooth_weight: float = 0.25,
    style_dropout: float = 0.20,
    context_noise: float = 0.06,
    warmup_epochs: int = 2,
    patience: int = 4,
    max_grad_norm: float = 1.0,
    device: str = "cpu",
    seed: int = 42,
) -> dict[str, Any]:
    """Fine-tune only upper transformer blocks (6, 7), out_norm, and head to avoid overfitting."""
    import random
    import torch
    from safetensors.torch import save_file

    train_rows = _load_jsonl(dataset_dir / "train.jsonl")
    val_rows = _load_jsonl(dataset_dir / "val.jsonl")
    if not train_rows or not val_rows:
        raise ValueError("Missing train.jsonl or val.jsonl rows")

    random.seed(seed)
    torch.manual_seed(seed)
    forecaster = load_timestral_forecaster(str(base_model), device=device)
    model = forecaster.model
    q_levels = tuple(forecaster.quantile_levels)

    # Selective freezing: only blocks 6, 7, out_norm, and head remain trainable
    unfrozen_prefixes = (
        "transformer.layers.6.",
        "transformer.layers.7.",
        "transformer.out_norm.",
        "head.",
    )
    total_params = 0
    trainable_params = 0
    for name, param in model.named_parameters():
        total_params += param.numel()
        keep = name.startswith(unfrozen_prefixes)
        param.requires_grad = keep
        if keep:
            trainable_params += param.numel()
    print(f"Selective freezing: trainable={trainable_params:,} / {total_params:,} ({100.0*trainable_params/total_params:.1f}%)")

    def iter_batches(rows: list[dict[str, Any]], shuffle: bool, ep_seed: int) -> list[list[dict[str, Any]]]:
        buckets: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for r in rows:
            key = (len(r["context"][0]), len(r["target"][0]))
            buckets.setdefault(key, []).append(r)
        batches: list[list[dict[str, Any]]] = []
        rng_l = random.Random(ep_seed)
        for b_rows in buckets.values():
            items = list(b_rows)
            if shuffle:
                rng_l.shuffle(items)
            for i in range(0, len(items), max(1, batch_size)):
                batches.append(items[i : i + max(1, batch_size)])
        if shuffle:
            rng_l.shuffle(batches)
        return batches

    def eval_loss() -> float:
        model.eval()
        losses: list[float] = []
        with torch.no_grad():
            for batch in iter_batches(val_rows, shuffle=False, ep_seed=seed):
                pred_q, tgt = _forward_batch(torch, forecaster, batch, device, style_dropout=0.0)
                loss = musical_pinball_smoothness_loss(pred_q, tgt, q_levels, smooth_weight=smooth_weight)
                losses.append(float(loss.item()))
        return sum(losses) / max(1, len(losses))

    init_val = eval_loss()
    opt_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(opt_params, lr=lr, weight_decay=weight_decay)

    def lr_lambda(ep_idx: int) -> float:
        if warmup_epochs > 0 and ep_idx < warmup_epochs:
            return float(ep_idx + 1) / float(warmup_epochs + 1)
        denom = max(1, epochs - warmup_epochs)
        prog = min(1.0, max(0.0, float(ep_idx - warmup_epochs) / float(denom)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    rng = random.Random(seed)
    best_val = init_val
    best_epoch = 0
    no_improve = 0
    history: list[dict[str, Any]] = []

    out_dir.mkdir(parents=True, exist_ok=True)
    for ep in range(1, epochs + 1):
        model.train()
        tr_losses: list[float] = []
        for batch in iter_batches(train_rows, shuffle=True, ep_seed=seed + ep * 131):
            optimizer.zero_grad(set_to_none=True)
            pred_q, tgt = _forward_batch(
                torch,
                forecaster,
                batch,
                device,
                style_dropout=style_dropout,
                context_noise=context_noise,
                rng=rng,
            )
            loss = musical_pinball_smoothness_loss(pred_q, tgt, q_levels, smooth_weight=smooth_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(opt_params, max_grad_norm)
            optimizer.step()
            tr_losses.append(float(loss.item()))
        cur_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        mean_tr = sum(tr_losses) / max(1, len(tr_losses))
        cur_val = eval_loss()
        history.append({
            "epoch": ep,
            "train_loss": round(mean_tr, 5),
            "val_loss": round(cur_val, 5),
            "lr": round(cur_lr, 7),
        })
        if cur_val < best_val:
            best_val = cur_val
            best_epoch = ep
            no_improve = 0
            _save_checkpoint(save_file, forecaster, out_dir)
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_epoch == 0:
        _save_checkpoint(save_file, forecaster, out_dir)

    report = {
        "base_model": str(base_model),
        "checkpoint_dir": str(out_dir),
        "device": device,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "epochs_requested": epochs,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "lr": lr,
        "weight_decay": weight_decay,
        "context_noise": context_noise,
        "warmup_epochs": warmup_epochs,
        "patience": patience,
        "train_windows": len(train_rows),
        "val_windows": len(val_rows),
        "initial_val_loss": round(init_val, 5),
        "best_val_loss": round(best_val, 5),
        "final_train_loss": history[-1]["train_loss"] if history else None,
        "history": history,
    }
    (out_dir / "training_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def slice_range(
    targets: list[list[float]],
    known_covs: list[list[float]],
    cat_covs: list[list[float]],
    start_idx: int,
    end_idx: int,
    context_len: int,
    horizon_len: int,
    stride: int,
    piece_id: str,
) -> list[dict[str, Any]]:
    sub_len = end_idx - start_idx
    win_len = context_len + horizon_len
    if sub_len < win_len:
        return []
    starts = list(range(start_idx, end_idx - win_len + 1, max(1, stride)))
    last_ok = end_idx - win_len
    if starts[-1] != last_ok:
        starts.append(last_ok)
    rows: list[dict[str, Any]] = []
    for s in starts:
        ce = s + context_len
        he = ce + horizon_len
        rows.append({
            "piece_id": piece_id,
            "composer": "Theo Charlier",
            "style_id": 1,
            "context": [[round(float(v), 5) for v in ch[s:ce]] for ch in targets],
            "target": [[round(float(v), 5) for v in ch[ce:he]] for ch in targets],
            "known_covariates": [[round(float(v), 5) for v in ch[s:he]] for ch in known_covs],
            "categorical_known_covariates": [[round(float(v), 5) for v in ch[s:he]] for ch in cat_covs],
        })
    return rows


def eval_rolling_bars1_16(
    forecaster: Any,
    model_name: str,
    charlier_open: ScoreIR,
    val_targets: list[list[float]],
) -> dict[str, Any]:
    part = charlier_open.parts[0]
    unrolled = unroll_part_measures(part.measures)
    play_notes, slur_spans = build_play_notes(part, unrolled)
    dyn_planner = DynamicCurvePlanner(part, unrolled, default_dynamic="mf")
    tempo_map = TempoMap(charlier_open, unrolled)

    plan = generate_timestral_curves(
        play_notes,
        slur_spans,
        dyn_planner,
        tempo_map.total_quarters,
        model_name=model_name,
        forecaster=forecaster,
        strength=1.0,
        quantile=0.5,
        instrument="trumpet_bb",
        style_id=1,
        tempo_source=tempo_map,
        window_context=32,
        window_horizon=24,
        window_stride=12,
        context_anchor=0.25,
        step_quarters=Fraction(1, 2),
    )

    n = min(len(val_targets[0]), len(plan.cc_offsets))
    preds = {
        "log_ioi_ratio": np.asarray(plan.log_ioi_ratios[:n], dtype=np.float64),
        "onset_micro_offset": np.asarray(plan.rubato_offsets[:n], dtype=np.float64),
        "velocity_residual": np.asarray(plan.velocity_offsets[:n], dtype=np.float64) / 14.0,
        "articulation_ratio": np.asarray(plan.articulation_scales[:n], dtype=np.float64) - 1.0,
        "cc11_envelope_residual": np.asarray(plan.cc_offsets[:n], dtype=np.float64) / 16.0,
    }
    out: dict[str, Any] = {}
    for ci, cname in enumerate(TARGET_CHANNEL_NAMES):
        tgt = np.asarray(val_targets[ci][:n], dtype=np.float64)
        pr = preds[cname]
        out[cname] = {
            "mae": round(float(np.mean(np.abs(pr - tgt))), 5),
            "pearson_r": round(_pearson(pr, tgt), 4),
            "pred_std": round(float(np.std(pr)), 4),
            "tgt_std": round(float(np.std(tgt)), 4),
        }
    return out


def main() -> None:
    print("=== 1. ALIGNING FULL 75-BAR ERIC AUBIER RECORDING ===")
    audio = aa.decode_audio_mono(AUBIER_MP3)
    print(f"Decoded audio: {len(audio)/44100.0:.2f}s")
    feats = aa.extract_audio_features(audio, start_offset_sec=0.0)
    tuning_off = aa.estimate_tuning_offset(feats, t_start=5.5, t_end=40.0)
    print(f"Estimated tuning offset: {tuning_off*100.0:+.1f} cents")

    score_notes = aa.parse_charlier2_score(TROMPETBOX_DIR / "assets/charlier-study2.js")
    aligned = aa.align_score_viterbi(score_notes, feats, tuning_off, t_min=5.4, t_max=242.0)
    n_ver = sum(1 for a in aligned if a["verified"])
    print(f"Viterbi verified notes: {n_ver}/{len(aligned)} ({100.0*n_ver/len(aligned):.1f}%)")

    score_full = import_charlier_js(TROMPETBOX_DIR / "assets/charlier-study2.js", "2")
    targets, known_covs, cat_covs, split_step, stats = extract_aubier_5ch_targets(
        score_full, aligned, feats, step_quarters=Fraction(1, 2)
    )
    print(f"Grid n_steps={stats['n_steps']}, Bar 17 split_step={split_step} (q={stats['bar17_quarter']}), global_scale={stats['global_scale']}")
    for cname, cs in stats["channels"].items():
        print(
            f"  {cname:22s}: train=[{cs['train_min']:+.3f}, {cs['train_max']:+.3f}] mean={cs['train_mean']:+.3f} std={cs['train_std']:.3f} | "
            f"val=[{cs['val_min']:+.3f}, {cs['val_max']:+.3f}] mean={cs['val_mean']:+.3f} std={cs['val_std']:.3f} | nan={cs['nan_count']}"
        )
        if cs["nan_count"] > 0:
            raise RuntimeError(f"NaNs found in {cname}")

    # Strict leakage-free dataset slices
    TRUMPET_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    n_steps = stats["n_steps"]
    val_rows = slice_range(targets, known_covs, cat_covs, 0, split_step, 32, 24, 8, "charlier2_bars1_16_val")
    train_rows_48 = slice_range(targets, known_covs, cat_covs, split_step, n_steps, 48, 24, 4, "charlier2_bars17_75_train")
    train_rows_32 = slice_range(targets, known_covs, cat_covs, split_step, n_steps, 32, 24, 4, "charlier2_bars17_75_train")
    train_rows = train_rows_48 + train_rows_32

    (TRUMPET_DATASET_DIR / "train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8"
    )
    (TRUMPET_DATASET_DIR / "val.jsonl").write_text(
        "\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8"
    )
    (TRUMPET_DATASET_DIR / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote train.jsonl ({len(train_rows)} windows: Bars 17..75) and val.jsonl ({len(val_rows)} windows: Bars 1..16)")

    print("\n=== 2. FINE-TUNING TIMESTRAL-5M (SELECTIVE LAYERS 6, 7 + HEAD) ===")
    train_report = finetune_trumpet_selective(
        TRUMPET_DATASET_DIR,
        TRUMPET_CKPT_DIR,
        base_model=PIANO_FT_CKPT,
        epochs=14,
        batch_size=8,
        lr=4e-5,
        weight_decay=0.05,
        smooth_weight=0.25,
        style_dropout=0.20,
        context_noise=0.06,
        warmup_epochs=2,
        patience=4,
        device="cpu",
        seed=42,
    )
    print(
        f"Training done: epochs_run={train_report['epochs_run']}, best_epoch={train_report['best_epoch']}, "
        f"init_val={train_report['initial_val_loss']} -> best_val={train_report['best_val_loss']}"
    )
    for h in train_report["history"]:
        print(f"  ep {h['epoch']:2d}: train={h['train_loss']:.5f} val={h['val_loss']} lr={h['lr']}")

    print("\n=== 3. HELD-OUT EVALUATION ON UNSEEN BARS 1..16 ===")
    charlier_open = slice_score_measures(score_full, max_measure=16)
    val_targets = [ch[:split_step] for ch in targets]

    eval_summary: dict[str, Any] = {"split": stats, "training": train_report, "window_val": {}, "rolling_bars1_16": {}}
    models_to_eval = [
        ("zeroshot_5m", "mistralai/Timestral-5M"),
        ("piano_ft", str(PIANO_FT_CKPT)),
        ("trumpet_ft", str(TRUMPET_CKPT_DIR)),
    ]
    for label, mid in models_to_eval:
        w_res = _eval_one_model(mid, val_rows, "cpu")
        fc = load_timestral_forecaster(mid, device="cpu")
        r_res = eval_rolling_bars1_16(fc, mid, charlier_open, val_targets)
        eval_summary["window_val"][label] = w_res
        eval_summary["rolling_bars1_16"][label] = r_res
        print(
            f"  [{label:11s}] bal_loss={w_res['balanced_pinball_loss']:.5f} raw_loss={w_res['raw_pinball_loss']:.5f} "
            f"cov={w_res['q10_q90_coverage']:.3f} | "
            f"win CC11 r={w_res['channels']['cc11_envelope_residual']['pearson_r']:+.3f} "
            f"vel r={w_res['channels']['velocity_residual']['pearson_r']:+.3f} "
            f"ioi r={w_res['channels']['log_ioi_ratio']['pearson_r']:+.3f} "
            f"art r={w_res['channels']['articulation_ratio']['pearson_r']:+.3f}"
        )
        print(
            f"                rolling CC11 r={r_res['cc11_envelope_residual']['pearson_r']:+.3f} (std={r_res['cc11_envelope_residual']['pred_std']:.3f}) "
            f"vel r={r_res['velocity_residual']['pearson_r']:+.3f} "
            f"ioi r={r_res['log_ioi_ratio']['pearson_r']:+.3f} "
            f"art r={r_res['articulation_ratio']['pearson_r']:+.3f}"
        )

    EVAL_OUT.write_text(json.dumps(eval_summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {EVAL_OUT}")

    print("\n=== 4. EXPORTING FINETUNED_TRUMPET VARIANT ===")
    fc_trumpet = load_timestral_forecaster(str(TRUMPET_CKPT_DIR), device="cpu")
    demo_data = json.loads(DEMO_DATA_JSON.read_text(encoding="utf-8"))
    export_specs = [
        ("charlier2", charlier_open),
        ("trumpet", ScoreIR.load_json(SHEET2MIDI_SRC.parent / "examples/solo_trumpet_expressive.json")),
    ]
    for key, sc in export_specs:
        perf = realize_score(
            sc,
            ppq=960,
            curve_model=str(TRUMPET_CKPT_DIR),
            curve_strength=1.0,
            curve_quantile=0.5,
            curve_style_id=1,
            curve_anchor=0.25,
            curve_rubato=1.55,
            curve_bloom=0.70,
            curve_breath=0.14,
            curve_forecaster=fc_trumpet,
        )
        mid_path = DEMO_DIR / f"{key}_finetuned_trumpet.mid"
        mid_bytes = write_midi(perf, mid_path)
        info = parse_midi(mid_bytes)
        issues = verify_midi(info)
        if issues:
            raise RuntimeError(f"MIDI verify failed for {mid_path.name}: {issues}")
        base_onsets = [n[0] for n in demo_data[key]["variants"]["baseline"]["notes"]]
        v_data = serialize_perf(perf, base_onsets, info)
        demo_data[key]["variants"]["finetuned_trumpet"] = v_data
        cvals = [c[1] for c in v_data["cc11"]] if v_data["cc11"] else [0]
        print(
            f"Exported {mid_path.name}: {v_data['total_notes']} notes, dur={v_data['duration']}s, "
            f"vel={v_data['vel_min']}..{v_data['vel_max']} (uniq={v_data['uniq_vel']}), "
            f"cc11={v_data['cc11_count']} ({min(cvals)}..{max(cvals)}), "
            f"bpm={v_data['bpm_min']}..{v_data['bpm_max']}, max_dt={v_data['max_dt_ms']}ms"
        )

    DEMO_DATA_JSON.write_text(json.dumps(demo_data, separators=(",", ":")), encoding="utf-8")
    print(f"Updated {DEMO_DATA_JSON} ({DEMO_DATA_JSON.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

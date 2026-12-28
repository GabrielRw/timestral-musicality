"""Build, train, and evaluate V4 16th note piece centered piano touch specialists.

Reuses the 1,992 already downloaded ASAP files in /tmp/asap_concert_v3/raw/ (no downloads needed).
Every specialist is trained directly from mistralai/Timestral-5M so keystroke velocity contour,
melody vs accompaniment voicing gap, downbeat accent, and finger articulation stay unmistakably distinct
even when CC64 sustain pedal is held 100 percent identical.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import statistics
import sys
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Any

from sheet2midi.ingest.musicxml import load_musicxml
from sheet2midi.midi.smf import decode_midi_notes, parse_midi
from sheet2midi.realize.dynamics import DynamicCurvePlanner
from sheet2midi.realize.performance import realize_score
from sheet2midi.realize.tempo import TempoMap
from sheet2midi.realize.timeline import build_play_notes, unroll_part_measures
from sheet2midi.realize.timestral_curves import (
    GENRE_IDS,
    V4_CHANNEL_SCALES,
    V2_TARGET_CHANNEL_NAMES,
    extract_v2_covariates,
    load_timestral_forecaster,
)
from sheet2midi.schema import PedalEvent, ScoreIR
from sheet2midi.train.finetune_timestral import (
    _to_float_tensor,
    finetune_timestral,
    musical_pinball_smoothness_loss,
)

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_concert_piano_v2 import (  # noqa: E402
    _clamp,
    _decode_midi_cc64,
    _interp_grid,
    _mean,
    _parse_annotations,
    _pearson,
    _piecewise_interp,
    _rolling_median,
    _seconds_to_quarters,
    _smooth,
    _std,
    _step_hold_grid,
    _tick_to_seconds,
)
from train_genre_and_pianist_v3 import (  # noqa: E402
    COMPOSER_TO_GENRE,
    HUANG_VAL_FOLDER,
    META_PATH,
    RAW_DIR,
    REQUIRED_COLS,
    YARDEN_VAL_FOLDER,
    _extract_pianist,
)

REPO_DIR = Path(__file__).resolve().parents[1]
WORK_DIR = Path("/tmp/asap_concert_v4")
CKPT_DIR = WORK_DIR / "ckpts"
EVAL_OUT = REPO_DIR / "results" / "touch_v4_eval.json"

STEP_Q = Fraction(1, 4)
STEP_F = 0.25
CONTEXT_LEN = 128
HORIZON_LEN = 32
MAX_PERFS_PER_PIECE = 4
PREPARE_WORKERS = 6

SPECIALISTS: tuple[str, ...] = ("baroque", "romantic", "impressionist", "yarden", "huang")

VAL_FOLDERS_BY_ERA: dict[str, tuple[str, ...]] = {
    "baroque": ("Bach/Prelude/bwv_846", "Bach/Fugue/bwv_846", "Bach/Prelude/bwv_857"),
    "romantic": (
        "Schumann/Arabeske",
        "Chopin/Berceuse_op_57",
        "Rachmaninoff/Preludes_op_23/4",
        "Schubert/Piano_Sonatas/664-2",
    ),
    "impressionist": ("Ravel/Pavane",),
}


def _nearest_grid(
    samples: list[tuple[float, float]],
    n_steps: int,
    step_f: float,
    default_val: float = 0.0,
) -> list[float]:
    """Nearest onset assignment so individual 16th note strikes stay razor sharp."""
    if not samples:
        return [default_val] * n_steps
    ordered = sorted(samples, key=lambda x: x[0])
    xs = [s[0] for s in ordered]
    ys = [s[1] for s in ordered]
    out: list[float] = []
    for i in range(n_steps):
        q = i * step_f
        pos = bisect_right(xs, q)
        if pos <= 0:
            out.append(ys[0])
        elif pos >= len(xs):
            out.append(ys[-1])
        else:
            d_left = q - xs[pos - 1]
            d_right = xs[pos] - q
            out.append(ys[pos - 1] if d_left <= d_right else ys[pos])
    return out


def _select_rows(rows: list[dict[str, str]]) -> dict[str, dict[str, list[dict[str, str]]]]:
    valid = [r for r in rows if all(bool(r.get(c, "").strip()) for c in REQUIRED_COLS) and r["composer"].strip() in COMPOSER_TO_GENRE]
    out: dict[str, dict[str, list[dict[str, str]]]] = {k: {"train": [], "val": []} for k in SPECIALISTS}

    for era in ("baroque", "romantic", "impressionist"):
        val_set = set(VAL_FOLDERS_BY_ERA[era])
        tr_by_f: dict[str, list[dict[str, str]]] = {}
        va_by_f: dict[str, list[dict[str, str]]] = {}
        for r in valid:
            if COMPOSER_TO_GENRE[r["composer"].strip()] != era:
                continue
            folder = r["folder"].strip()
            pianist = _extract_pianist(r["midi_performance"])
            if pianist == "Yarden" and folder == YARDEN_VAL_FOLDER:
                continue
            if folder in val_set:
                va_by_f.setdefault(folder, []).append(r)
            else:
                tr_by_f.setdefault(folder, []).append(r)
        for f in sorted(tr_by_f):
            items = sorted(tr_by_f[f], key=lambda x: x["midi_performance"])
            out[era]["train"].extend(items if era == "impressionist" else items[:MAX_PERFS_PER_PIECE])
        for f in VAL_FOLDERS_BY_ERA[era]:
            items = sorted(va_by_f.get(f, []), key=lambda x: x["midi_performance"])
            out[era]["val"].extend(items[:MAX_PERFS_PER_PIECE])

    for r in valid:
        p = _extract_pianist(r["midi_performance"])
        folder = r["folder"].strip()
        if p == "Yarden":
            key = "val" if folder == YARDEN_VAL_FOLDER else "train"
            out["yarden"][key].append(r)
        if p == "Huang":
            key = "val" if folder == HUANG_VAL_FOLDER else "train"
            out["huang"][key].append(r)
    return out


def _align_row_v4(row: dict[str, str], cached_score: dict[str, Any], stride: int) -> dict[str, Any] | None:
    composer = row["composer"].strip()
    genre = COMPOSER_TO_GENRE[composer]
    pianist = _extract_pianist(row["midi_performance"])
    perf_midi_path = RAW_DIR / row["midi_performance"].strip()
    perf_ann_path = RAW_DIR / row["performance_annotations"].strip()
    score_ann_path = RAW_DIR / row["midi_score_annotations"].strip()
    score_midi_path = RAW_DIR / row["midi_score"].strip()
    if not all(p.is_file() for p in (perf_midi_path, perf_ann_path, score_ann_path, score_midi_path)):
        return None

    score_beats_s = _parse_annotations(score_ann_path)
    perf_beats_s = _parse_annotations(perf_ann_path)
    if len(score_beats_s) != len(perf_beats_s) or len(score_beats_s) < 20:
        return None

    s_info = parse_midi(score_midi_path.read_bytes())
    beat_q = [
        _seconds_to_quarters(bs, int(s_info["ppq"]), list(s_info.get("tempo_changes") or []))
        for bs in score_beats_s
    ]
    clean_q: list[float] = []
    clean_pt: list[float] = []
    for bq, pt in zip(beat_q, perf_beats_s):
        if not clean_q or (bq > clean_q[-1] + 1e-4 and pt > clean_pt[-1] + 1e-4):
            clean_q.append(bq)
            clean_pt.append(pt)
    if len(clean_q) < 20:
        return None

    total_q = float(cached_score["total_q"])
    beat_span = clean_q[-1] - clean_q[0]
    if not (0.85 <= beat_span / max(1.0, total_q) <= 1.15):
        return None

    # Wider rubato reference (radius 32 beats) preserves genuine phrase decelerations and surges
    beat_spq: list[float] = []
    beat_mid_q: list[float] = []
    for i in range(len(clean_q) - 1):
        dq = clean_q[i + 1] - clean_q[i]
        dt = clean_pt[i + 1] - clean_pt[i]
        if dq > 0.05 and dt > 0.01:
            beat_spq.append(dt / dq)
            beat_mid_q.append(0.5 * (clean_q[i] + clean_q[i + 1]))
    if len(beat_spq) < 12:
        return None
    local_ref_spq = _rolling_median(beat_spq, radius=32)
    local_micro_spq = _rolling_median(beat_spq, radius=8)
    log_ioi_samples = [
        (beat_mid_q[i], _clamp(math.log(beat_spq[i] / max(1e-4, local_ref_spq[i])), -0.30, 0.30))
        for i in range(len(beat_spq))
    ]

    p_bytes = perf_midi_path.read_bytes()
    p_info = parse_midi(p_bytes)
    p_ppq = int(p_info["ppq"])
    p_tempos = list(p_info.get("tempo_changes") or [])
    p_notes_raw = decode_midi_notes(p_bytes)
    cc64_events = _decode_midi_cc64(p_bytes, p_ppq, p_tempos)

    p_by_pitch: dict[int, list[tuple[float, float, int, int]]] = {}
    for idx_n, pn in enumerate(p_notes_raw):
        t_on = _tick_to_seconds(int(pn["tick_on"]), p_ppq, p_tempos)
        t_off = _tick_to_seconds(int(pn["tick_off"]), p_ppq, p_tempos)
        p_by_pitch.setdefault(int(pn["pitch"]), []).append((t_on, t_off, int(pn["velocity"]), idx_n))

    used_perf_ids: set[int] = set()
    play_notes = cached_score["play_notes"]
    matched_by_onset: dict[float, list[tuple[int, float, float, int, float, float, int]]] = {}
    all_matched_vels: list[float] = []
    matched_count = 0
    for sn in play_notes:
        q_on = float(sn.onset)
        q_off = q_on + max(0.0625, float(sn.duration))
        exp_on = _piecewise_interp(clean_q, clean_pt, q_on)
        exp_off = _piecewise_interp(clean_q, clean_pt, q_off)
        cands = p_by_pitch.get(int(sn.pitch.midi), [])
        best = None
        best_err = 0.20
        for t_on, t_off, vel, pid in cands:
            if pid in used_perf_ids:
                continue
            err = abs(t_on - exp_on)
            if err <= best_err:
                best_err = err
                best = (t_on, t_off, vel, pid)
        if best is not None:
            used_perf_ids.add(best[3])
            matched_count += 1
            all_matched_vels.append(float(best[2]))
            matched_by_onset.setdefault(round(q_on, 4), []).append(
                (int(sn.pitch.midi), best[0], best[1], best[2], exp_on, max(0.03, exp_off - exp_on), int(sn.staff))
            )

    match_rate = matched_count / max(1, len(play_notes))
    if match_rate < 0.55 or len(matched_by_onset) < 20 or len(all_matched_vels) < 20:
        return None

    # Shared piece level mean preserves multi bar dynamic arcs AND the real melody vs accomp voicing gap
    piece_all_mean = _mean(all_matched_vels)
    has_multi_staff = any(x[6] >= 2 for g in matched_by_onset.values() for x in g)
    ordered_onsets = sorted(matched_by_onset.keys())

    raw_micro_q: list[float] = []
    mel_samples: list[tuple[float, float]] = []
    acc_samples: list[tuple[float, float]] = []
    art_samples: list[tuple[float, float]] = []
    async_samples: list[tuple[float, float]] = []
    db_vels: list[float] = []
    wk_vels: list[float] = []

    for q_on in ordered_onsets:
        group = matched_by_onset[q_on]
        mean_perf_s = sum(x[1] for x in group) / len(group)
        exp_s = group[0][4]
        loc_spq = max(0.15, _piecewise_interp(beat_mid_q, local_micro_spq, q_on))
        raw_micro_q.append((mean_perf_s - exp_s) / loc_spq)

        if has_multi_staff:
            rh_notes = [x for x in group if x[6] == 1]
            lh_notes = [x for x in group if x[6] >= 2]
            if rh_notes:
                top = max(rh_notes, key=lambda x: x[0])
                v_norm = _clamp((float(top[3]) - piece_all_mean) / 14.0, -2.5, 2.5)
                mel_samples.append((q_on, v_norm))
                if (q_on % 1.0) < 0.05:
                    db_vels.append(v_norm)
                else:
                    wk_vels.append(v_norm)
                actual_dur = max(0.02, top[2] - top[1])
                nom_dur = max(0.03, top[5])
                art_samples.append((q_on, _clamp(math.log(actual_dur / nom_dur), -0.60, 0.45)))
                if lh_notes:
                    mean_lh_s = sum(x[1] for x in lh_notes) / len(lh_notes)
                    async_samples.append((q_on, _clamp((top[1] - mean_lh_s) / loc_spq, -0.08, 0.08)))
            else:
                top = None
            acc_notes = [x for x in group if (x[6] >= 2) or (rh_notes and x is not top)]
        else:
            top = max(group, key=lambda x: x[0])
            v_norm = _clamp((float(top[3]) - piece_all_mean) / 14.0, -2.5, 2.5)
            mel_samples.append((q_on, v_norm))
            if (q_on % 1.0) < 0.05:
                db_vels.append(v_norm)
            else:
                wk_vels.append(v_norm)
            actual_dur = max(0.02, top[2] - top[1])
            nom_dur = max(0.03, top[5])
            art_samples.append((q_on, _clamp(math.log(actual_dur / nom_dur), -0.60, 0.45)))
            acc_notes = [x for x in group if x is not top]

        if acc_notes:
            acc_mean_v = sum(float(x[3]) for x in acc_notes) / len(acc_notes)
            acc_samples.append((q_on, _clamp((acc_mean_v - piece_all_mean) / 14.0, -2.5, 2.5)))

    if len(mel_samples) < 16:
        return None

    n_steps = max(1, int(math.floor(total_q / STEP_F)) + 1)
    micro_med = _rolling_median(raw_micro_q, radius=2)
    micro_samples = [
        (ordered_onsets[i], _clamp(raw_micro_q[i] - micro_med[i], -0.06, 0.06))
        for i in range(len(ordered_onsets))
    ]

    # Sharp 16th note keystrokes: NO smoothing on velocity or articulation
    log_ioi_grid = _smooth(_interp_grid(log_ioi_samples, n_steps, STEP_F, 0.0), radius=1)
    micro_grid = _interp_grid(micro_samples, n_steps, STEP_F, 0.0)
    vel_grid = _nearest_grid(mel_samples, n_steps, STEP_F, 0.0)
    art_grid = _nearest_grid(art_samples, n_steps, STEP_F, 0.0)
    if len(acc_samples) >= 12:
        acc_vel_grid: list[float | None] = _nearest_grid(acc_samples, n_steps, STEP_F, 0.0)
    else:
        acc_vel_grid = [None] * n_steps

    has_async = len(async_samples) >= 12
    async_grid: list[float | None] = (
        _smooth(_interp_grid(async_samples, n_steps, STEP_F, 0.0), radius=1) if has_async else [None] * n_steps
    )
    has_cc64 = len(cc64_events) >= 10
    if has_cc64:
        cc64_q_samples = [
            (_piecewise_interp(clean_pt, clean_q, t_cc), _clamp(val / 127.0, 0.0, 1.0))
            for t_cc, val in cc64_events
        ]
        cc64_vals = _step_hold_grid(cc64_q_samples, n_steps, STEP_F)
        cc64_grid: list[float | None] = cc64_vals
    else:
        cc64_vals = []
        cc64_grid = [None] * n_steps

    cov_cont, cov_cat = extract_v2_covariates(
        cached_score["play_notes"],
        cached_score["slur_spans"],
        cached_score["dyn"],
        cached_score["tm"],
        cached_score["total_q_frac"],
        instrument="piano",
        style_id=GENRE_IDS[genre],
        step_quarters=STEP_Q,
        genre=genre,
    )
    cov_len = len(cov_cont[0])
    if cov_len != n_steps:
        n_steps = min(n_steps, cov_len)
        log_ioi_grid = log_ioi_grid[:n_steps]
        micro_grid = micro_grid[:n_steps]
        vel_grid = vel_grid[:n_steps]
        art_grid = art_grid[:n_steps]
        acc_vel_grid = acc_vel_grid[:n_steps]
        async_grid = async_grid[:n_steps]
        cc64_grid = cc64_grid[:n_steps]
        cov_cont = [ch[:n_steps] for ch in cov_cont]
        cov_cat = [ch[:n_steps] for ch in cov_cat]

    targets: list[list[float | None]] = [
        log_ioi_grid,
        micro_grid,
        vel_grid,
        art_grid,
        acc_vel_grid,
        async_grid,
        cc64_grid,
    ]
    win_len = CONTEXT_LEN + HORIZON_LEN
    if n_steps < win_len:
        return None

    starts = list(range(0, n_steps - win_len + 1, stride))
    if starts[-1] != n_steps - win_len:
        starts.append(n_steps - win_len)

    windows: list[dict[str, Any]] = []
    piece_id = row["folder"].strip()
    perf_id = row["midi_performance"].strip()
    for s in starts:
        c_end = s + CONTEXT_LEN
        h_end = c_end + HORIZON_LEN
        windows.append(
            {
                "piece_id": piece_id,
                "perf_id": perf_id,
                "composer": composer,
                "genre": genre,
                "pianist": pianist,
                "style_id": GENRE_IDS[genre],
                "context": [[None if v is None else round(v, 5) for v in ch[s:c_end]] for ch in targets],
                "target": [[None if v is None else round(v, 5) for v in ch[c_end:h_end]] for ch in targets],
                "known_covariates": [[round(v, 5) for v in ch[s:h_end]] for ch in cov_cont],
                "categorical_known_covariates": [[int(round(v)) for v in ch[s:h_end]] for ch in cov_cat],
            }
        )

    mel_vals = [v for _, v in mel_samples]
    acc_vals = [v for _, v in acc_samples]
    art_vals = [v for _, v in art_samples]
    return {
        "folder": piece_id,
        "perf_id": perf_id,
        "match_rate": match_rate,
        "mel_mean": _mean(mel_vals),
        "mel_std": _std(mel_vals),
        "acc_mean": _mean(acc_vals) if acc_vals else 0.0,
        "acc_std": _std(acc_vals) if acc_vals else 0.0,
        "art_mean": _mean(art_vals),
        "art_std": _std(art_vals),
        "ioi_std": _std(log_ioi_grid),
        "downbeat_vel_bias": (_mean(db_vels) - _mean(wk_vels)) if (db_vels and wk_vels) else 0.0,
        "cc64_mean": _mean(cc64_vals) if cc64_vals else None,
        "windows": windows,
    }


def _process_folder_v4(args: tuple[str, list[dict[str, str]], int]) -> dict[str, Any]:
    folder, folder_rows, stride = args
    score_cache: dict[str, dict[str, Any] | None] = {}
    perfs: list[dict[str, Any]] = []
    skipped = 0
    for row in folder_rows:
        xml_rel = row["xml_score"].strip()
        if xml_rel not in score_cache:
            xml_path = RAW_DIR / xml_rel
            if not xml_path.is_file():
                score_cache[xml_rel] = None
            else:
                try:
                    score = load_musicxml(xml_path)
                    if not score.parts:
                        score_cache[xml_rel] = None
                    else:
                        part = score.parts[0]
                        unrolled = unroll_part_measures(part.measures)
                        play_notes, slur_spans = build_play_notes(part, unrolled)
                        if len(play_notes) < 20:
                            score_cache[xml_rel] = None
                        else:
                            score_cache[xml_rel] = {
                                "play_notes": play_notes,
                                "slur_spans": slur_spans,
                                "dyn": DynamicCurvePlanner(part, unrolled, default_dynamic="mf"),
                                "tm": TempoMap(score, unrolled),
                                "total_q": float(TempoMap(score, unrolled).total_quarters),
                                "total_q_frac": TempoMap(score, unrolled).total_quarters,
                            }
                except Exception:
                    score_cache[xml_rel] = None
        cached = score_cache[xml_rel]
        if cached is None:
            skipped += 1
            continue
        aligned = _align_row_v4(row, cached, stride)
        if aligned is None:
            skipped += 1
            continue
        perfs.append(aligned)
    return {"folder": folder, "perfs": perfs, "skipped": skipped}


def _round_robin_cap(by_key: dict[str, list[dict[str, Any]]], max_total: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    pools = {k: list(by_key[k]) for k in sorted(by_key)}
    for v in pools.values():
        rng.shuffle(v)
    total = sum(len(v) for v in pools.values())
    if total <= max_total:
        out = [x for v in pools.values() for x in v]
        rng.shuffle(out)
        return out
    out: list[dict[str, Any]] = []
    idx = 0
    keys = sorted(pools)
    while len(out) < max_total:
        added = False
        for k in keys:
            if idx < len(pools[k]):
                out.append(pools[k][idx])
                added = True
                if len(out) >= max_total:
                    break
        if not added:
            break
        idx += 1
    rng.shuffle(out)
    return out


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for w in rows:
            fh.write(json.dumps(w, separators=(",", ":")) + "\n")


def _compute_prior(perfs: list[dict[str, Any]], name: str) -> dict[str, Any]:
    cc_vals = [p["cc64_mean"] for p in perfs if p["cc64_mean"] is not None]
    mel_m = _mean([p["mel_mean"] for p in perfs])
    acc_m = _mean([p["acc_mean"] for p in perfs])
    return {
        "specialist": name,
        "performances": len(perfs),
        "works": len({p["folder"] for p in perfs}),
        "mean_match_rate": round(_mean([p["match_rate"] for p in perfs]), 4),
        "mel_mean": round(mel_m, 4),
        "mel_std": round(_mean([p["mel_std"] for p in perfs]), 4),
        "acc_mean": round(acc_m, 4),
        "acc_std": round(_mean([p["acc_std"] for p in perfs]), 4),
        "voicing_gap_midi": round((mel_m - acc_m) * 14.0, 2),
        "art_mean": round(_mean([p["art_mean"] for p in perfs]), 4),
        "art_std": round(_mean([p["art_std"] for p in perfs]), 4),
        "ioi_std": round(_mean([p["ioi_std"] for p in perfs]), 4),
        "downbeat_vel_bias": round(_mean([p["downbeat_vel_bias"] for p in perfs]), 4),
        "cc64_mean": round(_mean(cc_vals), 4) if cc_vals else 0.5,
    }


def stage_prepare() -> dict[str, Any]:
    rows = list(csv.DictReader(META_PATH.open("r", encoding="utf-8", newline="")))
    splits = _select_rows(rows)
    cfg = {
        "baroque": (32, 24, 2400, 120),
        "romantic": (32, 24, 2400, 120),
        "impressionist": (12, 24, 2400, 120),
        "yarden": (12, 12, 5000, 120),
        "huang": (12, 12, 5000, 120),
    }

    summary: dict[str, Any] = {}
    for name in SPECIALISTS:
        tr_stride, va_stride, tr_cap, va_cap = cfg[name]
        ds_dir = WORK_DIR / f"dataset_touch_{name}"
        print(f"Aligning V4 16th note touch dataset: {name}...")

        def _run(split_rows: list[dict[str, str]], st: int) -> tuple[list[dict[str, Any]], int]:
            by_f: dict[str, list[dict[str, str]]] = {}
            for r in split_rows:
                by_f.setdefault(r["folder"].strip(), []).append(r)
            tasks = [(f, by_f[f], st) for f in sorted(by_f)]
            perfs: list[dict[str, Any]] = []
            skipped = 0
            with ProcessPoolExecutor(max_workers=PREPARE_WORKERS) as pool:
                for res in pool.map(_process_folder_v4, tasks):
                    perfs.extend(res["perfs"])
                    skipped += res["skipped"]
            return perfs, skipped

        tr_perfs, tr_skip = _run(splits[name]["train"], tr_stride)
        va_perfs, va_skip = _run(splits[name]["val"], va_stride)

        tr_by_piece: dict[str, list[dict[str, Any]]] = {}
        for p in tr_perfs:
            tr_by_piece.setdefault(p["folder"], []).extend(p["windows"])
        va_by_piece: dict[str, list[dict[str, Any]]] = {}
        for p in va_perfs:
            va_by_piece.setdefault(p["folder"], []).extend(p["windows"])

        raw_tr = sum(len(v) for v in tr_by_piece.values())
        if name == "impressionist" and raw_tr < tr_cap and raw_tr > 0:
            rng = random.Random(42)
            base_pool = _round_robin_cap(tr_by_piece, raw_tr, seed=42)
            tr_wins = list(base_pool)
            while len(tr_wins) < tr_cap:
                extra = list(base_pool)
                rng.shuffle(extra)
                tr_wins.extend(extra[: tr_cap - len(tr_wins)])
        else:
            tr_wins = _round_robin_cap(tr_by_piece, tr_cap, seed=42)
        va_wins = _round_robin_cap(va_by_piece, va_cap, seed=99)

        assert {w["piece_id"] for w in tr_wins}.isdisjoint({w["piece_id"] for w in va_wins}), f"Leakage in {name}"
        _write_jsonl(ds_dir / "train.jsonl", tr_wins)
        _write_jsonl(ds_dir / "val.jsonl", va_wins)
        prior = _compute_prior(tr_perfs, name)
        (ds_dir / "touch_prior.json").write_text(json.dumps(prior, indent=2) + "\n", encoding="utf-8")

        summary[name] = {
            "train_windows": len(tr_wins),
            "val_windows": len(va_wins),
            "skipped_train": tr_skip,
            "skipped_val": va_skip,
            "prior": prior,
        }
        print(
            f"  {name:14s} | tr={len(tr_wins):4d} va={len(va_wins):3d} (skip={tr_skip}/{va_skip}) "
            f"| gap={prior['voicing_gap_midi']:+5.2f} | mel_std={prior['mel_std']:.3f} "
            f"| art={prior['art_mean']:+.3f} | db_bias={prior['downbeat_vel_bias']:+.3f} | ioi_std={prior['ioi_std']:.3f}"
        )

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    (WORK_DIR / "prepare_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def stage_train(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    torch.set_num_threads(max(1, int(args.threads)))
    name = args.specialist.strip().lower()
    ds_dir = WORK_DIR / f"dataset_touch_{name}"
    ckpt_out = CKPT_DIR / f"touch_{name}"
    is_solo = name in ("yarden", "huang")

    report = finetune_timestral(
        ds_dir,
        ckpt_out,
        base_model="timestral-5m",
        epochs=int(args.epochs) if args.epochs else (8 if is_solo else 6),
        batch_size=16 if is_solo else 24,
        lr=float(args.lr) if args.lr else (1.2e-4 if is_solo else 1.5e-4),
        weight_decay=2e-2 if is_solo else 1e-2,
        smooth_weight=0.06,
        std_weight=0.06,
        slope_weight=0.08,
        style_dropout=0.0,
        style_cov_dropout=0.0,
        context_noise=0.03,
        context_zero_prob=0.0,
        freeze_early_blocks=2 if is_solo else 0,
        channel_scales=V4_CHANNEL_SCALES,
        warmup_epochs=1,
        patience=3,
        device="cpu",
        seed=42 + SPECIALISTS.index(name),
    )
    shutil.copy2(ds_dir / "touch_prior.json", ckpt_out / "touch_prior.json")
    print(f"Touch V4 ({name}) training report:", json.dumps(report, indent=2))
    return report


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _eval_v4(forecaster: Any, label: str, val_rows: list[dict[str, Any]]) -> dict[str, Any]:
    import numpy as np
    import torch

    q_levels = tuple(forecaster.quantile_levels)
    ch_names = list(V2_TARGET_CHANNEL_NAMES)
    n_ch = len(ch_names)
    losses: list[float] = []
    ch_p: list[list[float]] = [[] for _ in range(n_ch)]
    ch_t: list[list[float]] = [[] for _ in range(n_ch)]
    for row in val_rows:
        ctx_arr = np.asarray(
            [[[float("nan") if v is None else float(v) for v in ch] for ch in row["context"]]], dtype=np.float32
        )
        known_arr = np.asarray([row["known_covariates"]], dtype=np.float32)
        cat_arr = np.asarray([row["categorical_known_covariates"]], dtype=np.float32)
        tgt_raw = row["target"]
        pred_len = len(tgt_raw[0])
        fc = forecaster.forecast(
            ctx_arr,
            prediction_length=pred_len,
            known_covariates=known_arr,
            categorical_known_covariates=cat_arr,
            symmetric_averaging=False,
            clip_nonnegative=False,
        )
        pred_q = fc.quantiles.detach().to(dtype=torch.float32)
        tgt_t = _to_float_tensor(torch, [tgt_raw], pred_q.device)
        loss = musical_pinball_smoothness_loss(
            pred_q, tgt_t, q_levels, smooth_weight=0.0, channel_scales=V4_CHANNEL_SCALES
        )
        losses.append(float(loss.item()))
        med = fc.median.detach().cpu().numpy()[0]
        for c in range(n_ch):
            for h in range(pred_len):
                tv = tgt_raw[c][h]
                if tv is None or not math.isfinite(float(tv)):
                    continue
                ch_p[c].append(float(med[c, h]))
                ch_t[c].append(float(tv))
    channels = {}
    for c, cn in enumerate(ch_names):
        if ch_p[c]:
            ps, ts = ch_p[c], ch_t[c]
            pstd = statistics.pstdev(ps) if len(ps) > 1 else 0.0
            tstd = statistics.pstdev(ts) if len(ts) > 1 else 0.0
            channels[cn] = {
                "mae": round(sum(abs(a - b) for a, b in zip(ps, ts)) / len(ps), 5),
                "pearson_r": round(_pearson(ps, ts), 4),
                "std_ratio": round((pstd / tstd) if tstd > 1e-8 else 0.0, 4),
            }
    return {
        "model": label,
        "val_windows": len(val_rows),
        "balanced_pinball_loss": round(_mean(losses), 5),
        "channels": channels,
    }


def _prep_traumerei(score: ScoreIR) -> ScoreIR:
    from sheet2midi.schema import TempoMark

    cloned = ScoreIR.from_dict(score.to_dict())
    existing = {(tm.measure, (tm.text or "").lower()) for tm in cloned.tempo_marks}
    for m_num in (9, 17):
        if (m_num, "a tempo") not in existing:
            cloned.tempo_marks.append(TempoMark(measure=m_num, onset=Fraction(0), text="a tempo"))
    cloned.tempo_marks.sort(key=lambda tm: (tm.measure, tm.onset))
    part = cloned.parts[0]
    if not part.pedals:
        part.pedals.append(PedalEvent(measure=1, onset=Fraction(0), kind="down"))
        for m_num in range(2, 25):
            part.pedals.append(PedalEvent(measure=m_num, onset=Fraction(0), kind="change"))
            if m_num not in (2, 6, 8, 10, 14, 18, 22, 24):
                part.pedals.append(PedalEvent(measure=m_num, onset=Fraction(2), kind="change"))
        part.pedals.append(PedalEvent(measure=24, onset=Fraction(15, 4), kind="up"))
    return cloned


def _perf_note_stats(perf, ppq: int) -> list[tuple[float, float, int, int]]:
    tempos = perf.tempo_events

    def t2s(tick: int) -> float:
        ch = sorted(tempos, key=lambda x: x[0]) if tempos else [(0, 120.0)]
        if ch[0][0] > 0:
            ch.insert(0, (0, 120.0))
        sec = 0.0
        for i, (et, bpm) in enumerate(ch):
            if et >= tick:
                break
            nt = ch[i + 1][0] if i + 1 < len(ch) else tick
            se = min(tick, nt)
            if se > et:
                sec += ((se - et) / ppq) * (60.0 / max(1.0, float(bpm)))
        return sec

    out = []
    for n in sorted(perf.tracks[0].notes, key=lambda x: (x.tick_on, x.pitch)):
        out.append((t2s(n.tick_on), t2s(n.tick_off), int(n.pitch), int(n.velocity)))
    return out


def stage_eval_all(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    torch.set_num_threads(max(1, int(args.threads)))
    fc_zs = load_timestral_forecaster("timestral-5m", device="cpu")
    fcs = {name: load_timestral_forecaster(str(CKPT_DIR / f"touch_{name}"), device="cpu") for name in SPECIALISTS}

    # 1. Held out 16th note touch benchmarks
    bench: dict[str, Any] = {}
    for name in SPECIALISTS:
        val_rows = _load_jsonl(WORK_DIR / f"dataset_touch_{name}" / "val.jsonl")
        print(f"[Bench] {name} ({len(val_rows)} val windows)...")
        r_zs = _eval_v4(fc_zs, "timestral-5m", val_rows)
        r_sp = _eval_v4(fcs[name], f"touch_{name}", val_rows)
        bench[name] = {
            "zero_shot_5m": r_zs,
            "specialist": r_sp,
            "pinball_delta": round(r_sp["balanced_pinball_loss"] - r_zs["balanced_pinball_loss"], 5),
        }

    # 2. Same Pedal Keystroke Proof on unseen showcase scores
    examples = REPO_DIR / "examples"
    scores = {
        "bach_bwv846": (ScoreIR.load_json(examples / "bach_prelude_c_bwv846.json"), None),
        "traumerei": (_prep_traumerei(load_musicxml(examples / "schumann_traumerei.musicxml")), 64.0),
        "satie_gym1": (ScoreIR.load_json(examples / "satie_gymnopedie_1.json"), None),
    }
    test_matrix = {
        "bach_bwv846": [("baroque", "baroque"), ("romantic", "romantic")],
        "traumerei": [("baroque", "baroque"), ("romantic", "romantic"), ("yarden", "romantic"), ("huang", "romantic")],
        "satie_gym1": [("baroque", "baroque"), ("impressionist", "impressionist")],
    }
    same_pedal_proof: dict[str, Any] = {}
    for piece_key, pairs in test_matrix.items():
        sc, def_bpm = scores[piece_key]
        piece_notes: dict[str, list[tuple[float, float, int, int]]] = {}
        piece_stats: dict[str, Any] = {}
        for sp_name, genre_tag in pairs:
            perf = realize_score(
                sc,
                ppq=960,
                default_bpm=def_bpm,
                curve_model=str(CKPT_DIR / f"touch_{sp_name}"),
                curve_forecaster=fcs[sp_name],
                curve_strength=1.0,
                curve_anchor=0.08,
                curve_rubato=1.0,
                curve_genre=genre_tag,
                curve_piano_touch_v4=True,
                curve_use_learned_pedal=False,
                curve_hand_asynchrony=0.0,
            )
            ns = _perf_note_stats(perf, 960)
            piece_notes[sp_name] = ns
            vels = [x[3] for x in ns]
            durs_ms = [(x[1] - x[0]) * 1000.0 for x in ns]
            # Melody vs accomp gap computed from simultaneous pitch groups
            by_on: dict[int, list[tuple[int, int]]] = {}
            for n in perf.tracks[0].notes:
                by_on.setdefault(n.tick_on, []).append((n.pitch, n.velocity))
            mels, accs = [], []
            for g in by_on.values():
                if len(g) >= 2:
                    sg = sorted(g, key=lambda x: x[0])
                    mels.append(sg[-1][1])
                    accs.extend(x[1] for x in sg[:-1])
            gap = round(_mean(mels) - _mean(accs), 2) if (mels and accs) else 0.0
            piece_stats[sp_name] = {
                "notes": len(ns),
                "vel_mean": round(_mean(vels), 2),
                "vel_std": round(statistics.pstdev(vels), 2),
                "vel_min": min(vels),
                "vel_max": max(vels),
                "voicing_gap": gap,
                "dur_mean_ms": round(_mean(durs_ms), 1),
                "cc64_events": sum(1 for c in perf.tracks[0].ccs if c.controller == 64),
            }
        # Compute pairwise keystroke differences
        pair_diffs: dict[str, Any] = {}
        keys = [p[0] for p in pairs]
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                ka, kb = keys[i], keys[j]
                na, nb = piece_notes[ka], piece_notes[kb]
                dv = [abs(a[3] - b[3]) for a, b in zip(na, nb)]
                dd = [abs((a[1] - a[0]) - (b[1] - b[0])) * 1000.0 for a, b in zip(na, nb)]
                dt = [abs(a[0] - b[0]) * 1000.0 for a, b in zip(na, nb)]
                pair_diffs[f"{ka}_vs_{kb}"] = {
                    "mean_abs_vel_diff": round(_mean(dv), 2),
                    "max_vel_diff": max(dv),
                    "mean_abs_dur_diff_ms": round(_mean(dd), 1),
                    "mean_abs_onset_diff_ms": round(_mean(dt), 1),
                }
        same_pedal_proof[piece_key] = {"stats": piece_stats, "pairwise_diffs": pair_diffs}

    payload = {
        "dataset_summary": json.loads((WORK_DIR / "prepare_summary.json").read_text(encoding="utf-8"))
        if (WORK_DIR / "prepare_summary.json").is_file()
        else {},
        "heldout_16th_benchmarks": bench,
        "same_pedal_keystroke_proof": same_pedal_proof,
        "training_reports": {
            n: json.loads((CKPT_DIR / f"touch_{n}" / "training_report.json").read_text(encoding="utf-8"))
            for n in SPECIALISTS
            if (CKPT_DIR / f"touch_{n}" / "training_report.json").is_file()
        },
    }
    EVAL_OUT.parent.mkdir(parents=True, exist_ok=True)
    EVAL_OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved V4 touch evaluation to {EVAL_OUT}")
    print("\n=== Held Out 16th Note Pinball Loss ===")
    for n in SPECIALISTS:
        b = bench[n]
        print(
            f"  {n:14s} | ZS={b['zero_shot_5m']['balanced_pinball_loss']:.5f} "
            f"| V4={b['specialist']['balanced_pinball_loss']:.5f} (delta={b['pinball_delta']:+.5f})"
        )
    print("\n=== Same Pedal Keystroke Differences (IDENTICAL CC64!) ===")
    for pk, pv in same_pedal_proof.items():
        print(f"  Piece: {pk}")
        for pair_k, d in pv["pairwise_diffs"].items():
            print(
                f"    {pair_k:26s} | mean|d_vel|={d['mean_abs_vel_diff']:5.2f} (max={d['max_vel_diff']:2d}) "
                f"| mean|d_dur|={d['mean_abs_dur_diff_ms']:5.1f}ms | mean|d_onset|={d['mean_abs_onset_diff_ms']:5.1f}ms"
            )
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description="V4 16th note piano touch pipeline.")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--train", action="store_true")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--specialist", type=str, default="baroque", choices=SPECIALISTS)
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.0)
    p.add_argument("--threads", type=int, default=max(1, os.cpu_count() or 4))
    args = p.parse_args()
    if args.prepare:
        stage_prepare()
    if args.train:
        stage_train(args)
    if args.eval:
        stage_eval_all(args)


if __name__ == "__main__":
    main()

"""Download, align, train, and evaluate 4 era multi genre and single pianist Timestral 5M V3 models."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import shutil
import statistics
import time
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path
from typing import Any

from sheet2midi.ingest.musicxml import load_musicxml
from sheet2midi.midi.smf import decode_midi_notes, parse_midi
from sheet2midi.realize.dynamics import DynamicCurvePlanner
from sheet2midi.realize.tempo import TempoMap
from sheet2midi.realize.timeline import build_play_notes, unroll_part_measures
from sheet2midi.realize.timestral_curves import (
    GENRE_IDS,
    GENRE_NAMES,
    V2_CHANNEL_SCALES,
    V2_TARGET_CHANNEL_NAMES,
    build_expressive_seed,
    encode_genre_binary_channels,
    extract_v2_covariates,
    load_timestral_forecaster,
    resolve_timestral_model_id,
)
from sheet2midi.train.finetune_timestral import (
    _to_float_tensor,
    finetune_timestral,
    musical_pinball_smoothness_loss,
)

# Reuse proven ASAP alignment helpers from train_concert_piano_v2
import sys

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

REPO_DIR = Path(__file__).resolve().parents[1]
V1_RAW_DIR = Path("/tmp/asap_concert_piano/raw")
V1_META_PATH = Path("/tmp/asap_concert_piano/metadata.csv")
V2_RAW_DIR = Path("/tmp/asap_concert_v2/raw")
V2_CKPT_DIR = REPO_DIR / "checkpoints" / "piano-concert"

WORK_DIR = Path("/tmp/asap_concert_v3")
RAW_DIR = WORK_DIR / "raw"
META_PATH = WORK_DIR / "metadata.csv"

DS_MULTIGENRE = WORK_DIR / "dataset_multigenre"
DS_YARDEN = WORK_DIR / "dataset_yarden"
DS_HUANG = WORK_DIR / "dataset_huang"

CKPT_DIR = WORK_DIR / "ckpts"
DEFAULT_BASE_CKPT = CKPT_DIR / "v3_multigenre"
DEFAULT_YARDEN_CKPT = CKPT_DIR / "v3_yarden"
DEFAULT_HUANG_CKPT = CKPT_DIR / "v3_huang"

DEFAULT_GENRE_EVAL_OUT = WORK_DIR / "eval_genre_v3.json"
DEFAULT_FINAL_EVAL_OUT = REPO_DIR / "results" / "genre_and_pianist_v3_eval.json"

META_URL = "https://raw.githubusercontent.com/fosfrancesco/asap-dataset/master/metadata.csv"
RAW_BASE = "https://raw.githubusercontent.com/fosfrancesco/asap-dataset/master/"

REQUIRED_COLS = (
    "xml_score",
    "midi_score",
    "midi_score_annotations",
    "midi_performance",
    "performance_annotations",
)

COMPOSER_TO_GENRE: dict[str, str] = {
    "Bach": "baroque",
    "Haydn": "classical",
    "Mozart": "classical",
    "Beethoven": "classical",
    "Chopin": "romantic",
    "Schumann": "romantic",
    "Schubert": "romantic",
    "Liszt": "romantic",
    "Rachmaninoff": "romantic",
    "Balakirev": "romantic",
    "Brahms": "romantic",
    "Glinka": "romantic",
    "Debussy": "impressionist",
    "Ravel": "impressionist",
    "Scriabin": "impressionist",
}

BASE_VAL_FOLDERS: tuple[str, ...] = (
    "Bach/Prelude/bwv_846",
    "Bach/Fugue/bwv_846",
    "Bach/Prelude/bwv_857",
    "Beethoven/Piano_Sonatas/26-2",
    "Schumann/Arabeske",
    "Chopin/Berceuse_op_57",
    "Rachmaninoff/Preludes_op_23/4",
    "Schubert/Piano_Sonatas/664-2",
    "Ravel/Pavane",
)

YARDEN_VAL_FOLDER = "Schumann/Kreisleriana/4"
HUANG_VAL_FOLDER = "Beethoven/Piano_Sonatas/26-2"

CONTEXT_LEN = 96
HORIZON_LEN = 32
MAX_PERFS_PER_PIECE = 4
WINDOWS_PER_GENRE_TRAIN = 2000
MAX_VAL_WINDOWS = 480
PREPARE_WORKERS = 6
DOWNLOAD_WORKERS = 16


def _extract_pianist(midi_perf_rel: str) -> str:
    fn = midi_perf_rel.strip().split("/")[-1]
    m = re.match(r"^([A-Za-z]+)", fn)
    return m.group(1) if m else fn


def _load_metadata() -> list[dict[str, str]]:
    if not META_PATH.is_file():
        META_PATH.parent.mkdir(parents=True, exist_ok=True)
        if V1_META_PATH.is_file():
            shutil.copy2(V1_META_PATH, META_PATH)
        else:
            req = urllib.request.Request(META_URL, headers={"User-Agent": "timestral-musicality/3.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                META_PATH.write_bytes(resp.read())
    with META_PATH.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _is_complete(row: dict[str, str]) -> bool:
    return all(bool(row.get(c, "").strip()) for c in REQUIRED_COLS)


def _select_all_rows(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    val_set = set(BASE_VAL_FOLDERS)
    base_train_by_folder: dict[str, list[dict[str, str]]] = {}
    base_val_by_folder: dict[str, list[dict[str, str]]] = {}
    yarden_train: list[dict[str, str]] = []
    yarden_val: list[dict[str, str]] = []
    huang_train: list[dict[str, str]] = []
    huang_val: list[dict[str, str]] = []

    for r in rows:
        if not _is_complete(r):
            continue
        composer = r["composer"].strip()
        if composer not in COMPOSER_TO_GENRE:
            continue
        folder = r["folder"].strip()
        pianist = _extract_pianist(r["midi_performance"])

        # Collect single pianist splits independently first
        if pianist == "Yarden":
            if folder == YARDEN_VAL_FOLDER:
                yarden_val.append(r)
            else:
                yarden_train.append(r)
        if pianist == "Huang":
            if folder == HUANG_VAL_FOLDER:
                huang_val.append(r)
            else:
                huang_train.append(r)

        # Keep Yarden's recording of Schumann/Kreisleriana/4 out of base training too
        if pianist == "Yarden" and folder == YARDEN_VAL_FOLDER:
            continue

        if folder in val_set:
            base_val_by_folder.setdefault(folder, []).append(r)
        else:
            base_train_by_folder.setdefault(folder, []).append(r)

    base_train: list[dict[str, str]] = []
    for folder in sorted(base_train_by_folder):
        items = sorted(base_train_by_folder[folder], key=lambda x: x["midi_performance"])
        genre = COMPOSER_TO_GENRE[items[0]["composer"].strip()]
        if genre == "impressionist":
            base_train.extend(items)
        else:
            base_train.extend(items[:MAX_PERFS_PER_PIECE])

    base_val: list[dict[str, str]] = []
    for folder in BASE_VAL_FOLDERS:
        items = sorted(base_val_by_folder.get(folder, []), key=lambda x: x["midi_performance"])
        base_val.extend(items[:MAX_PERFS_PER_PIECE])

    return {
        "base_train": base_train,
        "base_val": base_val,
        "yarden_train": sorted(yarden_train, key=lambda x: (x["folder"], x["midi_performance"])),
        "yarden_val": sorted(yarden_val, key=lambda x: x["midi_performance"]),
        "huang_train": sorted(huang_train, key=lambda x: (x["folder"], x["midi_performance"])),
        "huang_val": sorted(huang_val, key=lambda x: x["midi_performance"]),
    }


def _fetch_one(rel: str) -> tuple[str, str]:
    dest = RAW_DIR / rel
    if dest.is_file() and dest.stat().st_size > 0:
        return rel, "exists"
    dest.parent.mkdir(parents=True, exist_ok=True)
    for src_root in (V2_RAW_DIR, V1_RAW_DIR):
        cached = src_root / rel
        if cached.is_file() and cached.stat().st_size > 0:
            shutil.copy2(cached, dest)
            return rel, "copied"
    quoted = urllib.parse.quote(rel, safe="/")
    url = RAW_BASE + quoted
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "timestral-musicality/3.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            if not data:
                raise ValueError("empty response")
            tmp_dest = dest.with_suffix(dest.suffix + ".part")
            tmp_dest.write_bytes(data)
            tmp_dest.replace(dest)
            return rel, "downloaded"
        except Exception as exc:
            if attempt == 2:
                return rel, f"error:{exc}"
            time.sleep(0.5 * (attempt + 1))
    return rel, "error:exhausted"


def stage_download() -> None:
    rows = _load_metadata()
    splits = _select_all_rows(rows)
    for k, v in splits.items():
        print(f"  Split {k:14s}: {len(v):3d} perfs across {len({r['folder'] for r in v}):3d} works")

    rel_paths: set[str] = set()
    for split_rows in splits.values():
        for r in split_rows:
            for col in REQUIRED_COLS:
                rel_paths.add(r[col].strip())
    ordered = sorted(rel_paths)
    print(f"Preparing {len(ordered)} unique files in {RAW_DIR} ({DOWNLOAD_WORKERS} workers)...")

    counts = {"exists": 0, "copied": 0, "downloaded": 0, "error": 0}
    errors: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        futures = {pool.submit(_fetch_one, rel): rel for rel in ordered}
        done = 0
        for fut in as_completed(futures):
            rel, status = fut.result()
            done += 1
            if status in counts:
                counts[status] += 1
            else:
                counts["error"] += 1
                errors.append((rel, status))
            if done % 200 == 0 or done == len(ordered):
                print(
                    f"  Progress {done}/{len(ordered)} "
                    f"(exists={counts['exists']}, copied={counts['copied']}, "
                    f"downloaded={counts['downloaded']}, errors={counts['error']})"
                )

    if errors:
        print(f"Download warnings ({len(errors)} failures):")
        for rel, err in errors[:15]:
            print(f"  WARN {rel}: {err}")
    print(f"Download stage complete: {counts}")


def _align_row_v3(
    row: dict[str, str],
    cached_score: dict[str, Any],
    stride: int,
) -> dict[str, Any] | None:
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
    ratio = beat_span / max(1.0, total_q)
    if not (0.85 <= ratio <= 1.15):
        return None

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
    local_ref_spq = _rolling_median(beat_spq, radius=16)
    local_micro_spq = _rolling_median(beat_spq, radius=8)
    log_ioi_samples = [
        (beat_mid_q[i], _clamp(math.log(beat_spq[i] / max(1e-4, local_ref_spq[i])), -0.24, 0.24))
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
            matched_by_onset.setdefault(round(q_on, 4), []).append(
                (int(sn.pitch.midi), best[0], best[1], best[2], exp_on, max(0.03, exp_off - exp_on), int(sn.staff))
            )

    match_rate = matched_count / max(1, len(play_notes))
    if match_rate < 0.55 or len(matched_by_onset) < 16:
        return None

    has_multi_staff = any(x[6] >= 2 for g in matched_by_onset.values() for x in g)
    ordered_onsets = sorted(matched_by_onset.keys())
    raw_micro_q: list[float] = []
    mel_raw: list[tuple[float, float]] = []
    acc_raw: list[tuple[float, float]] = []
    top_art_samples: list[tuple[float, float]] = []
    async_samples: list[tuple[float, float]] = []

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
                mel_raw.append((q_on, float(top[3])))
                actual_dur = max(0.02, top[2] - top[1])
                nom_dur = max(0.03, top[5])
                top_art_samples.append((q_on, _clamp(math.log(actual_dur / nom_dur), -0.30, 0.30)))
                if lh_notes:
                    mean_lh_s = sum(x[1] for x in lh_notes) / len(lh_notes)
                    async_samples.append((q_on, _clamp((top[1] - mean_lh_s) / loc_spq, -0.08, 0.08)))
            else:
                top = None
            acc_notes = [x for x in group if (x[6] >= 2) or (rh_notes and x is not top)]
        else:
            top = max(group, key=lambda x: x[0])
            mel_raw.append((q_on, float(top[3])))
            actual_dur = max(0.02, top[2] - top[1])
            nom_dur = max(0.03, top[5])
            top_art_samples.append((q_on, _clamp(math.log(actual_dur / nom_dur), -0.30, 0.30)))
            acc_notes = [x for x in group if x is not top]

        if acc_notes:
            acc_raw.append((q_on, sum(float(x[3]) for x in acc_notes) / len(acc_notes)))

    if len(mel_raw) < 12:
        return None

    step_q = Fraction(1, 2)
    step_f = 0.5
    n_steps = max(1, int(math.floor(total_q / step_f)) + 1)

    micro_med = _rolling_median(raw_micro_q, radius=2)
    micro_samples = [
        (ordered_onsets[i], _clamp(raw_micro_q[i] - micro_med[i], -0.06, 0.06))
        for i in range(len(ordered_onsets))
    ]
    vel_med = _rolling_median([v for _, v in mel_raw], radius=16)
    vel_samples = [
        (mel_raw[i][0], _clamp((mel_raw[i][1] - vel_med[i]) / 14.0, -1.5, 1.5))
        for i in range(len(mel_raw))
    ]

    log_ioi_grid = _smooth(_interp_grid(log_ioi_samples, n_steps, step_f, 0.0), radius=1)
    micro_grid = _interp_grid(micro_samples, n_steps, step_f, 0.0)
    vel_grid = _smooth(_interp_grid(vel_samples, n_steps, step_f, 0.0), radius=1)
    art_grid = _smooth(_interp_grid(top_art_samples, n_steps, step_f, 0.0), radius=1)

    if len(acc_raw) >= 12:
        acc_med = _rolling_median([v for _, v in acc_raw], radius=16)
        acc_samples = [
            (acc_raw[i][0], _clamp((acc_raw[i][1] - acc_med[i]) / 14.0, -1.5, 1.5))
            for i in range(len(acc_raw))
        ]
        acc_vel_grid: list[float | None] = _smooth(_interp_grid(acc_samples, n_steps, step_f, 0.0), radius=1)
    else:
        acc_vel_grid = [None] * n_steps

    has_async = len(async_samples) >= 12
    if has_async:
        async_grid: list[float | None] = _smooth(_interp_grid(async_samples, n_steps, step_f, 0.0), radius=1)
    else:
        async_grid = [None] * n_steps

    has_cc64 = len(cc64_events) >= 10
    if has_cc64:
        cc64_q_samples = [
            (_piecewise_interp(clean_pt, clean_q, t_cc), _clamp(val / 127.0, 0.0, 1.0))
            for t_cc, val in cc64_events
        ]
        cc64_vals = _step_hold_grid(cc64_q_samples, n_steps, step_f)
        cc64_grid: list[float | None] = cc64_vals
    else:
        cc64_grid = [None] * n_steps

    cov_cont, cov_cat = extract_v2_covariates(
        cached_score["play_notes"],
        cached_score["slur_spans"],
        cached_score["dyn"],
        cached_score["tm"],
        cached_score["total_q_frac"],
        instrument="piano",
        style_id=GENRE_IDS[genre],
        step_quarters=step_q,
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

    # Verify strict {0.0, 1.0} binary genre channels before windowing
    for ch_idx in range(18, 22):
        vals = set(cov_cont[ch_idx])
        if not vals.issubset({0.0, 1.0}):
            raise ValueError(f"Non binary value in genre channel {ch_idx}: {vals}")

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

    cc64_present = [v for v in cc64_grid if v is not None]
    return {
        "folder": piece_id,
        "perf_id": perf_id,
        "composer": composer,
        "genre": genre,
        "pianist": pianist,
        "match_rate": match_rate,
        "has_cc64": has_cc64,
        "has_async": has_async,
        "gt_ioi_std": _std(log_ioi_grid),
        "gt_art_mean": _mean(art_grid),
        "gt_vel_std": _std(vel_grid),
        "gt_cc64_mean": _mean(cc64_present) if cc64_present else None,
        "windows": windows,
    }


def _process_folder_v3(args: tuple[str, list[dict[str, str]], int]) -> dict[str, Any]:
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
                            dyn = DynamicCurvePlanner(part, unrolled, default_dynamic="mf")
                            tm = TempoMap(score, unrolled)
                            score_cache[xml_rel] = {
                                "play_notes": play_notes,
                                "slur_spans": slur_spans,
                                "dyn": dyn,
                                "tm": tm,
                                "total_q": float(tm.total_quarters),
                                "total_q_frac": tm.total_quarters,
                            }
                except Exception as exc:
                    print(f"  WARN score parse failed {xml_rel}: {exc}")
                    score_cache[xml_rel] = None

        cached = score_cache[xml_rel]
        if cached is None:
            skipped += 1
            continue

        aligned = _align_row_v3(row, cached, stride)
        if aligned is None:
            skipped += 1
            continue
        perfs.append(aligned)

    return {"folder": folder, "perfs": perfs, "skipped": skipped}


def _round_robin_cap(by_key: dict[str, list[dict[str, Any]]], max_total: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    pools: dict[str, list[dict[str, Any]]] = {}
    for k in sorted(by_key):
        items = list(by_key[k])
        rng.shuffle(items)
        pools[k] = items
    total = sum(len(v) for v in pools.values())
    if total <= max_total:
        out = [x for items in pools.values() for x in items]
        rng.shuffle(out)
        return out
    out: list[dict[str, Any]] = []
    idx = 0
    keys = sorted(pools.keys())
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


def _genre_ground_truth_stats(perfs: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for g in GENRE_NAMES:
        gs = [p for p in perfs if p["genre"] == g]
        cc_vals = [p["gt_cc64_mean"] for p in gs if p["gt_cc64_mean"] is not None]
        out[g] = {
            "performances": len(gs),
            "works": len({p["folder"] for p in gs}),
            "mean_match_rate": round(_mean([p["match_rate"] for p in gs]), 4),
            "ioi_std_mean": round(_mean([p["gt_ioi_std"] for p in gs]), 5),
            "art_mean": round(_mean([p["gt_art_mean"] for p in gs]), 5),
            "vel_std_mean": round(_mean([p["gt_vel_std"] for p in gs]), 5),
            "cc64_mean": round(_mean(cc_vals), 4) if cc_vals else 0.0,
            "cc64_coverage": round(len(cc_vals) / max(1, len(gs)), 4),
        }
    return out


def stage_prepare() -> dict[str, Any]:
    rows = _load_metadata()
    splits = _select_all_rows(rows)

    def _run_group(group_rows: list[dict[str, str]], default_stride: int, imp_stride: int | None = None) -> tuple[list[dict[str, Any]], int]:
        by_folder: dict[str, list[dict[str, str]]] = {}
        for r in group_rows:
            by_folder.setdefault(r["folder"].strip(), []).append(r)
        tasks = []
        for folder in sorted(by_folder):
            f_rows = by_folder[folder]
            genre = COMPOSER_TO_GENRE[f_rows[0]["composer"].strip()]
            st = imp_stride if (imp_stride is not None and genre == "impressionist") else default_stride
            tasks.append((folder, f_rows, st))
        perfs: list[dict[str, Any]] = []
        skipped = 0
        done = 0
        with ProcessPoolExecutor(max_workers=PREPARE_WORKERS) as pool:
            for res in pool.map(_process_folder_v3, tasks):
                done += 1
                perfs.extend(res["perfs"])
                skipped += res["skipped"]
                if done % 30 == 0 or done == len(tasks):
                    print(f"    Processed {done}/{len(tasks)} works (ok={len(perfs)}, skip={skipped})")
        return perfs, skipped

    print("Aligning base_train (stride 24, Impressionist stride 10)...")
    base_train_perfs, skip_bt = _run_group(splits["base_train"], default_stride=24, imp_stride=10)
    print("Aligning base_val (stride 16)...")
    base_val_perfs, skip_bv = _run_group(splits["base_val"], default_stride=16, imp_stride=16)
    print("Aligning yarden_train / yarden_val (stride 8)...")
    yarden_train_perfs, skip_yt = _run_group(splits["yarden_train"], default_stride=8)
    yarden_val_perfs, skip_yv = _run_group(splits["yarden_val"], default_stride=8)
    print("Aligning huang_train / huang_val (stride 8)...")
    huang_train_perfs, skip_ht = _run_group(splits["huang_train"], default_stride=8)
    huang_val_perfs, skip_hv = _run_group(splits["huang_val"], default_stride=8)

    # Balanced 4 genre train dataset (2000 per genre = 8000 total)
    train_windows: list[dict[str, Any]] = []
    train_genre_counts: dict[str, int] = {}
    for g in GENRE_NAMES:
        by_piece: dict[str, list[dict[str, Any]]] = {}
        for p in base_train_perfs:
            if p["genre"] == g:
                by_piece.setdefault(p["folder"], []).extend(p["windows"])
        raw_cnt = sum(len(v) for v in by_piece.values())
        if raw_cnt >= WINDOWS_PER_GENRE_TRAIN:
            sampled = _round_robin_cap(by_piece, WINDOWS_PER_GENRE_TRAIN, seed=42 + GENRE_IDS[g])
        else:
            # Light balanced oversampling for the smaller Impressionist canon
            rng = random.Random(42 + GENRE_IDS[g])
            base_pool = _round_robin_cap(by_piece, raw_cnt, seed=42 + GENRE_IDS[g])
            sampled = list(base_pool)
            while base_pool and len(sampled) < WINDOWS_PER_GENRE_TRAIN:
                extra = list(base_pool)
                rng.shuffle(extra)
                sampled.extend(extra[: WINDOWS_PER_GENRE_TRAIN - len(sampled)])
        train_genre_counts[g] = len(sampled)
        train_windows.extend(sampled)
    random.Random(42).shuffle(train_windows)

    # Balanced 4 era held out validation set
    val_by_genre_piece: dict[str, dict[str, list[dict[str, Any]]]] = {g: {} for g in GENRE_NAMES}
    for p in base_val_perfs:
        val_by_genre_piece[p["genre"]].setdefault(p["folder"], []).extend(p["windows"])
    per_genre_val_cap = MAX_VAL_WINDOWS // len(GENRE_NAMES)
    val_windows: list[dict[str, Any]] = []
    val_genre_counts: dict[str, int] = {}
    for g in GENRE_NAMES:
        capped = _round_robin_cap(val_by_genre_piece[g], per_genre_val_cap, seed=99 + GENRE_IDS[g])
        val_genre_counts[g] = len(capped)
        val_windows.extend(capped)
    random.Random(99).shuffle(val_windows)

    _write_jsonl(DS_MULTIGENRE / "train.jsonl", train_windows)
    _write_jsonl(DS_MULTIGENRE / "val.jsonl", val_windows)

    # Single pianist datasets
    yt_windows = [w for p in yarden_train_perfs for w in p["windows"]]
    yv_windows = [w for p in yarden_val_perfs for w in p["windows"]]
    random.Random(101).shuffle(yt_windows)
    _write_jsonl(DS_YARDEN / "train.jsonl", yt_windows)
    _write_jsonl(DS_YARDEN / "val.jsonl", yv_windows)

    ht_windows = [w for p in huang_train_perfs for w in p["windows"]]
    hv_windows = [w for p in huang_val_perfs for w in p["windows"]]
    random.Random(202).shuffle(ht_windows)
    _write_jsonl(DS_HUANG / "train.jsonl", ht_windows)
    _write_jsonl(DS_HUANG / "val.jsonl", hv_windows)

    # Leakage & integrity assertions
    bt_pieces = {w["piece_id"] for w in train_windows}
    bv_pieces = {w["piece_id"] for w in val_windows}
    assert bt_pieces.isdisjoint(bv_pieces), f"Base train/val overlap: {bt_pieces & bv_pieces}"
    assert not any(w["pianist"] == "Yarden" and w["piece_id"] == YARDEN_VAL_FOLDER for w in train_windows)
    assert all(w["piece_id"] != YARDEN_VAL_FOLDER for w in yt_windows)
    assert all(w["piece_id"] != HUANG_VAL_FOLDER for w in ht_windows)
    for ds_name, ws in (("multigenre_train", train_windows[:200]), ("multigenre_val", val_windows), ("yarden", yt_windows[:100]), ("huang", ht_windows[:100])):
        for w in ws:
            for ch_idx in range(18, 22):
                for v in w["known_covariates"][ch_idx]:
                    assert v in (0.0, 1.0), f"Non binary genre value in {ds_name} ch{ch_idx}: {v}"
            for row_c in w["known_covariates"]:
                for v in row_c:
                    assert math.isfinite(v), f"Non finite covariate in {ds_name}"

    summary = {
        "context_len": CONTEXT_LEN,
        "horizon_len": HORIZON_LEN,
        "target_channels": list(V2_TARGET_CHANNEL_NAMES),
        "skipped": {
            "base_train": skip_bt,
            "base_val": skip_bv,
            "yarden_train": skip_yt,
            "yarden_val": skip_yv,
            "huang_train": skip_ht,
            "huang_val": skip_hv,
        },
        "multigenre": {
            "train_windows_total": len(train_windows),
            "train_windows_by_genre": train_genre_counts,
            "val_windows_total": len(val_windows),
            "val_windows_by_genre": val_genre_counts,
            "val_pieces": sorted(bv_pieces),
            "ground_truth_by_genre_train": _genre_ground_truth_stats(base_train_perfs),
            "ground_truth_by_genre_val": _genre_ground_truth_stats(base_val_perfs),
        },
        "yarden": {
            "train_perfs": len(yarden_train_perfs),
            "train_works": len({p["folder"] for p in yarden_train_perfs}),
            "train_windows": len(yt_windows),
            "val_folder": YARDEN_VAL_FOLDER,
            "val_perfs": len(yarden_val_perfs),
            "val_windows": len(yv_windows),
            "mean_match_rate": round(_mean([p["match_rate"] for p in yarden_train_perfs + yarden_val_perfs]), 4),
        },
        "huang": {
            "train_perfs": len(huang_train_perfs),
            "train_works": len({p["folder"] for p in huang_train_perfs}),
            "train_windows": len(ht_windows),
            "val_folder": HUANG_VAL_FOLDER,
            "val_perfs": len(huang_val_perfs),
            "val_windows": len(hv_windows),
            "mean_match_rate": round(_mean([p["match_rate"] for p in huang_train_perfs + huang_val_perfs]), 4),
        },
    }
    (WORK_DIR / "prepare_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (DS_MULTIGENRE / "stats.json").write_text(json.dumps(summary["multigenre"], indent=2) + "\n", encoding="utf-8")
    (DS_YARDEN / "stats.json").write_text(json.dumps(summary["yarden"], indent=2) + "\n", encoding="utf-8")
    (DS_HUANG / "stats.json").write_text(json.dumps(summary["huang"], indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _eval_model(
    forecaster: Any,
    model_label: str,
    val_rows: list[dict[str, Any]],
    *,
    force_genre: str | None = None,
    neutral_context: bool = False,
) -> dict[str, Any]:
    import numpy as np
    import torch

    q_levels = tuple(forecaster.quantile_levels)
    q10_level = min(q_levels, key=lambda lv: abs(lv - 0.1))
    q90_level = min(q_levels, key=lambda lv: abs(lv - 0.9))
    ch_names = list(V2_TARGET_CHANNEL_NAMES)
    n_ch = len(ch_names)

    balanced_losses: list[float] = []
    cov_hits = 0
    cov_total = 0
    ch_preds: list[list[float]] = [[] for _ in range(n_ch)]
    ch_tgts: list[list[float]] = [[] for _ in range(n_ch)]
    per_genre_losses: dict[str, list[float]] = {g: [] for g in GENRE_NAMES}
    per_genre_ch: dict[str, dict[str, list[float]]] = {
        g: {"ioi": [], "art": [], "vel": [], "cc64": []} for g in GENRE_NAMES
    }

    for row in val_rows:
        if neutral_context:
            ctx_len = len(row["context"][0])
            ctx_arr = np.zeros((1, n_ch, ctx_len), dtype=np.float32)
            ctx_arr[0, 6, :] = 0.5
        else:
            ctx_arr = np.asarray(
                [[[float("nan") if v is None else float(v) for v in ch] for ch in row["context"]]],
                dtype=np.float32,
            )

        known_list = [list(ch) for ch in row["known_covariates"]]
        if force_genre is not None:
            g_rows = encode_genre_binary_channels(force_genre, len(known_list[0]))
            for offset in range(4):
                known_list[18 + offset] = g_rows[offset]
        known_arr = np.asarray([known_list], dtype=np.float32)

        cat_list = [list(ch) for ch in row["categorical_known_covariates"]]
        if force_genre is not None:
            cat_list[3] = [GENRE_IDS[force_genre]] * len(cat_list[3])
        cat_arr = np.asarray([cat_list], dtype=np.float32)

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
        bal_loss = musical_pinball_smoothness_loss(
            pred_q, tgt_t, q_levels, smooth_weight=0.0, channel_scales=V2_CHANNEL_SCALES
        )
        lv = float(bal_loss.item())
        balanced_losses.append(lv)
        g_true = row.get("genre", "")
        if g_true in per_genre_losses:
            per_genre_losses[g_true].append(lv)

        med = fc.median.detach().cpu().numpy()[0]
        q10 = fc.quantile(q10_level).detach().cpu().numpy()[0]
        q90 = fc.quantile(q90_level).detach().cpu().numpy()[0]
        if g_true in per_genre_ch:
            per_genre_ch[g_true]["ioi"].extend(float(x) for x in med[0, :pred_len])
            per_genre_ch[g_true]["vel"].extend(float(x) for x in med[2, :pred_len])
            per_genre_ch[g_true]["art"].extend(float(x) for x in med[3, :pred_len])
            per_genre_ch[g_true]["cc64"].extend(float(x) for x in med[6, :pred_len])

        for c_idx in range(n_ch):
            for h_idx in range(pred_len):
                tv = tgt_raw[c_idx][h_idx]
                if tv is None or not math.isfinite(float(tv)):
                    continue
                tv_f = float(tv)
                ch_preds[c_idx].append(float(med[c_idx, h_idx]))
                ch_tgts[c_idx].append(tv_f)
                cov_total += 1
                if float(q10[c_idx, h_idx]) <= tv_f <= float(q90[c_idx, h_idx]):
                    cov_hits += 1

    per_channel: dict[str, dict[str, float]] = {}
    for c_idx, cname in enumerate(ch_names):
        ps = ch_preds[c_idx]
        ts = ch_tgts[c_idx]
        if ps:
            mae = sum(abs(p - t) for p, t in zip(ps, ts)) / len(ps)
            corr = _pearson(ps, ts)
            pred_std = statistics.pstdev(ps) if len(ps) > 1 else 0.0
            tgt_std = statistics.pstdev(ts) if len(ts) > 1 else 0.0
            std_ratio = (pred_std / tgt_std) if tgt_std > 1e-8 else 0.0
            pred_mean = _mean(ps)
        else:
            mae = corr = pred_std = tgt_std = std_ratio = pred_mean = 0.0
        per_channel[cname] = {
            "mae": round(mae, 5),
            "mean": round(pred_mean, 5),
            "pearson_r": round(corr, 4),
            "pred_std": round(pred_std, 5),
            "tgt_std": round(tgt_std, 5),
            "std_ratio": round(std_ratio, 4),
        }

    per_genre = {}
    for g in GENRE_NAMES:
        if per_genre_losses[g]:
            per_genre[g] = {
                "windows": len(per_genre_losses[g]),
                "balanced_pinball": round(_mean(per_genre_losses[g]), 5),
                "ioi_std": round(_std(per_genre_ch[g]["ioi"]), 5),
                "art_mean": round(_mean(per_genre_ch[g]["art"]), 5),
                "vel_std": round(_std(per_genre_ch[g]["vel"]), 5),
                "cc64_mean": round(_mean(per_genre_ch[g]["cc64"]), 4),
            }

    return {
        "model": model_label,
        "val_windows": len(val_rows),
        "balanced_pinball_loss": round(_mean(balanced_losses), 5),
        "q10_q90_coverage": round(cov_hits / max(1, cov_total), 4),
        "channels": per_channel,
        "per_genre": per_genre,
    }


def stage_train_base(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    torch.set_num_threads(max(1, int(args.threads)))
    report = finetune_timestral(
        DS_MULTIGENRE,
        Path(args.ckpt_out),
        base_model="timestral-5m",
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        weight_decay=1e-2,
        smooth_weight=0.12,
        std_weight=0.04,
        slope_weight=0.06,
        style_dropout=0.15,
        style_cov_dropout=0.0,
        context_noise=0.03,
        context_zero_prob=float(args.context_zero_prob),
        freeze_early_blocks=0,
        warmup_epochs=1,
        patience=3,
        device="cpu",
        seed=42,
    )
    print("Base multi genre training report:", json.dumps(report, indent=2))
    return report


def stage_eval_genre(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    torch.set_num_threads(max(1, int(args.threads)))
    val_rows = _load_jsonl(DS_MULTIGENRE / "val.jsonl")
    base_ckpt = Path(args.ckpt_out)

    print(f"Evaluating zero shot 5M on {len(val_rows)} 4 era val windows...")
    fc_zs = load_timestral_forecaster("timestral-5m", device="cpu")
    res_zs = _eval_model(fc_zs, "timestral-5m", val_rows)

    print(f"Evaluating V2 piano-concert on {len(val_rows)} 4 era val windows...")
    fc_v2 = load_timestral_forecaster(str(V2_CKPT_DIR), device="cpu")
    res_v2 = _eval_model(fc_v2, "v2_piano_concert", val_rows)

    print(f"Evaluating V3 multi genre ({base_ckpt}) on {len(val_rows)} 4 era val windows...")
    fc_v3 = load_timestral_forecaster(str(base_ckpt), device="cpu")
    res_v3_true = _eval_model(fc_v3, "v3_multigenre_true", val_rows)

    # Opposite genre swap ablation under real context
    swap_map = {
        "baroque": "romantic",
        "romantic": "baroque",
        "classical": "impressionist",
        "impressionist": "classical",
    }
    swap_real: dict[str, Any] = {}
    for g_true, g_wrong in swap_map.items():
        subset = [r for r in val_rows if r.get("genre") == g_true]
        if not subset:
            continue
        r_true = _eval_model(fc_v3, f"real_true_{g_true}", subset, force_genre=g_true, neutral_context=False)
        r_wrong = _eval_model(fc_v3, f"real_swap_{g_true}_as_{g_wrong}", subset, force_genre=g_wrong, neutral_context=False)
        swap_real[g_true] = {
            "wrong_genre": g_wrong,
            "true_pinball": r_true["balanced_pinball_loss"],
            "wrong_pinball": r_wrong["balanced_pinball_loss"],
            "pinball_benefit": round(r_wrong["balanced_pinball_loss"] - r_true["balanced_pinball_loss"], 5),
            "true_cc64_mean": r_true["channels"]["cc64_pedal_depth"]["mean"],
            "wrong_cc64_mean": r_wrong["channels"]["cc64_pedal_depth"]["mean"],
            "true_art_mean": r_true["channels"]["articulation_ratio"]["mean"],
            "wrong_art_mean": r_wrong["channels"]["articulation_ratio"]["mean"],
            "true_ioi_std": r_true["channels"]["log_ioi_ratio"]["pred_std"],
            "wrong_ioi_std": r_wrong["channels"]["log_ioi_ratio"]["pred_std"],
        }

    # Neutral cold start genre probe (same zeroed context + same score, varying ONLY binary genre code)
    probe_subset = val_rows[: min(160, len(val_rows))]
    neutral_probe: dict[str, Any] = {}
    for g in GENRE_NAMES:
        r_n = _eval_model(fc_v3, f"neutral_{g}", probe_subset, force_genre=g, neutral_context=True)
        neutral_probe[g] = {
            "balanced_pinball": r_n["balanced_pinball_loss"],
            "ioi_std": r_n["channels"]["log_ioi_ratio"]["pred_std"],
            "vel_std": r_n["channels"]["velocity_residual"]["pred_std"],
            "art_mean": r_n["channels"]["articulation_ratio"]["mean"],
            "cc64_mean": r_n["channels"]["cc64_pedal_depth"]["mean"],
            "cc64_std": r_n["channels"]["cc64_pedal_depth"]["pred_std"],
        }

    cc64_baroque_vs_romantic = round(
        neutral_probe["romantic"]["cc64_mean"] - neutral_probe["baroque"]["cc64_mean"], 4
    )
    payload = {
        "base_ckpt": str(base_ckpt),
        "zero_shot_5m": res_zs,
        "v2_piano_concert": res_v2,
        "v3_multigenre": res_v3_true,
        "swap_ablation_real_context": swap_real,
        "neutral_context_genre_probe": neutral_probe,
        "neutral_cc64_romantic_minus_baroque": cc64_baroque_vs_romantic,
    }
    eval_out = Path(args.eval_out)
    eval_out.parent.mkdir(parents=True, exist_ok=True)
    eval_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved genre evaluation to {eval_out}")
    print(json.dumps(payload, indent=2))
    return payload



def stage_train_pianist(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    torch.set_num_threads(max(1, int(args.threads)))
    pianist = args.pianist.strip().lower()
    ds_dir = DS_YARDEN if pianist == "yarden" else DS_HUANG
    ckpt_out = Path(args.ckpt_out) if args.ckpt_out else (DEFAULT_YARDEN_CKPT if pianist == "yarden" else DEFAULT_HUANG_CKPT)
    base_ckpt = Path(args.base_ckpt)

    report = finetune_timestral(
        ds_dir,
        ckpt_out,
        base_model=str(base_ckpt),
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        smooth_weight=0.10,
        std_weight=0.05,
        slope_weight=0.06,
        style_dropout=0.10,
        style_cov_dropout=0.0,
        context_noise=0.03,
        context_zero_prob=float(args.context_zero_prob),
        freeze_early_blocks=int(args.freeze_early_blocks),
        warmup_epochs=1,
        patience=int(args.patience),
        device="cpu",
        seed=42 if pianist == "yarden" else 77,
    )
    print(f"Pianist ({pianist}) training report:", json.dumps(report, indent=2))
    return report


def stage_eval_pianists(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    torch.set_num_threads(max(1, int(args.threads)))
    base_ckpt = Path(args.base_ckpt)
    yarden_ckpt = Path(args.yarden_ckpt)
    huang_ckpt = Path(args.huang_ckpt)

    val_multigenre = _load_jsonl(DS_MULTIGENRE / "val.jsonl")
    val_yarden = _load_jsonl(DS_YARDEN / "val.jsonl")
    val_huang = _load_jsonl(DS_HUANG / "val.jsonl")

    models = [
        ("v3_multigenre_base", load_timestral_forecaster(str(base_ckpt), device="cpu")),
        ("piano_yarden", load_timestral_forecaster(str(yarden_ckpt), device="cpu")),
        ("piano_huang", load_timestral_forecaster(str(huang_ckpt), device="cpu")),
    ]
    eval_sets = [
        ("yarden_heldout_kreisleriana4", val_yarden),
        ("huang_heldout_beethoven26_2", val_huang),
        ("general_4era_val", val_multigenre),
    ]

    matrix: dict[str, dict[str, Any]] = {}
    for m_name, fc in models:
        matrix[m_name] = {}
        for s_name, rows in eval_sets:
            print(f"Evaluating {m_name} on {s_name} ({len(rows)} windows)...")
            matrix[m_name][s_name] = _eval_model(fc, m_name, rows)

    genre_eval = {}
    genre_eval_path = Path(args.genre_eval_in)
    if genre_eval_path.is_file():
        genre_eval = json.loads(genre_eval_path.read_text(encoding="utf-8"))

    prep_summary = {}
    prep_path = WORK_DIR / "prepare_summary.json"
    if prep_path.is_file():
        prep_summary = json.loads(prep_path.read_text(encoding="utf-8"))

    payload = {
        "dataset_summary": prep_summary,
        "genre_evaluation": genre_eval,
        "single_pianist_cross_matrix": matrix,
        "training_reports": {
            "v3_multigenre": json.loads((base_ckpt / "training_report.json").read_text(encoding="utf-8"))
            if (base_ckpt / "training_report.json").is_file()
            else {},
            "piano_yarden": json.loads((yarden_ckpt / "training_report.json").read_text(encoding="utf-8"))
            if (yarden_ckpt / "training_report.json").is_file()
            else {},
            "piano_huang": json.loads((huang_ckpt / "training_report.json").read_text(encoding="utf-8"))
            if (huang_ckpt / "training_report.json").is_file()
            else {},
        },
    }
    out_path = Path(args.eval_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved combined V3 evaluation to {out_path}")
    for m_name in matrix:
        print(
            f"  {m_name:20s} | "
            f"Yarden={matrix[m_name]['yarden_heldout_kreisleriana4']['balanced_pinball_loss']:.5f} | "
            f"Huang={matrix[m_name]['huang_heldout_beethoven26_2']['balanced_pinball_loss']:.5f} | "
            f"4Era={matrix[m_name]['general_4era_val']['balanced_pinball_loss']:.5f}"
        )
    return payload


def stage_split_eras() -> dict[str, Any]:
    train_rows = _load_jsonl(DS_MULTIGENRE / "train.jsonl")
    val_rows = _load_jsonl(DS_MULTIGENRE / "val.jsonl")
    summary: dict[str, Any] = {}
    for g in GENRE_NAMES:
        era_dir = WORK_DIR / f"dataset_era_{g}"
        g_tr = [r for r in train_rows if r.get("genre") == g]
        g_va = [r for r in val_rows if r.get("genre") == g]
        _write_jsonl(era_dir / "train.jsonl", g_tr)
        _write_jsonl(era_dir / "val.jsonl", g_va)
        summary[g] = {"train_windows": len(g_tr), "val_windows": len(g_va), "dir": str(era_dir)}
        print(f"  Era {g:14s}: {len(g_tr):4d} train / {len(g_va):3d} val -> {era_dir}")
    return summary


def stage_train_era(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    torch.set_num_threads(max(1, int(args.threads)))
    era = args.era.strip().lower()
    ds_dir = WORK_DIR / f"dataset_era_{era}"
    ckpt_out = Path(args.ckpt_out) if args.ckpt_out != str(DEFAULT_BASE_CKPT) else (CKPT_DIR / f"era_{era}")
    base_ckpt = Path(args.base_ckpt)

    report = finetune_timestral(
        ds_dir,
        ckpt_out,
        base_model=str(base_ckpt),
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        smooth_weight=0.10,
        std_weight=0.05,
        slope_weight=0.06,
        style_dropout=0.0,
        style_cov_dropout=0.0,
        context_noise=0.03,
        context_zero_prob=0.0,
        freeze_early_blocks=int(args.freeze_early_blocks),
        warmup_epochs=1,
        patience=int(args.patience),
        device="cpu",
        seed=100 + GENRE_IDS[era],
    )
    print(f"Era ({era}) training report:", json.dumps(report, indent=2))
    return report


def _identical_context_piece_probe(models: list[tuple[str, Any]]) -> dict[str, Any]:
    """Run all era specialists on the exact same score and non constant Classical warm start context."""
    import numpy as np
    from sheet2midi.schema import PedalEvent, ScoreIR

    examples_dir = REPO_DIR / "examples"

    def _prep_traumerei() -> ScoreIR:
        s = load_musicxml(examples_dir / "schumann_traumerei.musicxml")
        cloned = ScoreIR.from_dict(s.to_dict())
        part = cloned.parts[0]
        if not part.pedals:
            part.pedals.append(PedalEvent(measure=1, onset=Fraction(0), kind="down"))
            for m_num in range(2, 25):
                part.pedals.append(PedalEvent(measure=m_num, onset=Fraction(0), kind="change"))
            part.pedals.append(PedalEvent(measure=24, onset=Fraction(15, 4), kind="up"))
        return cloned

    pieces = [
        ("bach_bwv846", ScoreIR.load_json(examples_dir / "bach_prelude_c_bwv846.json"), None),
        ("schumann_traumerei", _prep_traumerei(), 64.0),
        ("satie_gym1", ScoreIR.load_json(examples_dir / "satie_gymnopedie_1.json"), None),
    ]

    results: dict[str, Any] = {}
    for p_name, score, default_bpm in pieces:
        part = score.parts[0]
        unrolled = unroll_part_measures(part.measures)
        play_notes, slur_spans = build_play_notes(part, unrolled)
        dyn = DynamicCurvePlanner(part, unrolled, default_dynamic="mf")
        tm = TempoMap(score, unrolled, default_bpm=default_bpm)
        cov_cont, cov_cat = extract_v2_covariates(
            play_notes,
            slur_spans,
            dyn,
            tm,
            tm.total_quarters,
            instrument="piano",
            style_id=GENRE_IDS["classical"],
            step_quarters=Fraction(1, 2),
            genre="classical",
        )
        n_steps = len(cov_cont[0])
        ctx_len = min(96, max(32, n_steps // 2))
        pred_len = min(32, n_steps - ctx_len)
        base_seed = build_expressive_seed(cov_cont[:14], ctx_len, style_id=GENRE_IDS["classical"], genre="classical")
        acc_seed = [_clamp(0.60 * base_seed[2][i] + 0.12 * cov_cont[7][i], -1.5, 1.5) for i in range(ctx_len)]
        ped_seed = [0.08 if cov_cont[16][i] > 0.45 else 0.42 for i in range(ctx_len)]
        ctx_7 = [
            list(base_seed[0]),
            list(base_seed[1]),
            list(base_seed[2]),
            list(base_seed[3]),
            acc_seed,
            [0.01 * math.sin(i * 0.5) for i in range(ctx_len)],
            ped_seed,
        ]
        ctx_arr = np.asarray([ctx_7], dtype=np.float32)
        known_arr = np.asarray([[ch[: ctx_len + pred_len] for ch in cov_cont]], dtype=np.float32)
        cat_arr = np.asarray([[ch[: ctx_len + pred_len] for ch in cov_cat]], dtype=np.float32)

        piece_out: dict[str, Any] = {}
        for m_name, fc in models:
            res = fc.forecast(
                ctx_arr,
                prediction_length=pred_len,
                known_covariates=known_arr,
                categorical_known_covariates=cat_arr,
                symmetric_averaging=False,
                clip_nonnegative=False,
            )
            med = res.median.detach().cpu().numpy()[0]
            piece_out[m_name] = {
                "ioi_std": round(float(np.std(med[0, :pred_len])), 5),
                "mel_vel_std": round(float(np.std(med[2, :pred_len])), 5),
                "acc_vel_std": round(float(np.std(med[4, :pred_len])), 5),
                "art_mean": round(float(np.mean(med[3, :pred_len])), 5),
                "cc64_mean": round(float(np.mean(med[6, :pred_len])), 4),
                "cc64_std": round(float(np.std(med[6, :pred_len])), 4),
            }
        results[p_name] = piece_out
    return results


def stage_eval_all_v3(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    torch.set_num_threads(max(1, int(args.threads)))
    base_ckpt = Path(args.base_ckpt)
    yarden_ckpt = Path(args.yarden_ckpt)
    huang_ckpt = Path(args.huang_ckpt)

    val_multigenre = _load_jsonl(DS_MULTIGENRE / "val.jsonl")
    val_yarden = _load_jsonl(DS_YARDEN / "val.jsonl")
    val_huang = _load_jsonl(DS_HUANG / "val.jsonl")
    val_by_era = {g: [r for r in val_multigenre if r.get("genre") == g] for g in GENRE_NAMES}

    fc_base = load_timestral_forecaster(str(base_ckpt), device="cpu")
    era_fcs = {g: load_timestral_forecaster(str(CKPT_DIR / f"era_{g}"), device="cpu") for g in GENRE_NAMES}
    fc_yarden = load_timestral_forecaster(str(yarden_ckpt), device="cpu")
    fc_huang = load_timestral_forecaster(str(huang_ckpt), device="cpu")

    # Proof 1: 4x4 Genre Specialist Cross Matrix
    genre_models = [("v3_multigenre_base", fc_base)] + [(f"era_{g}", era_fcs[g]) for g in GENRE_NAMES]
    genre_matrix: dict[str, dict[str, Any]] = {}
    for m_name, fc in genre_models:
        genre_matrix[m_name] = {}
        for g_eval in GENRE_NAMES:
            rows = val_by_era[g_eval]
            print(f"[Proof 1] {m_name:20s} on held out {g_eval:13s} ({len(rows)} windows)...")
            genre_matrix[m_name][g_eval] = _eval_model(fc, m_name, rows)

    # Proof 2: Identical Context Cross Genre Behavioral Probe
    print("[Proof 2] Running identical context behavioral probe across 3 unseen pieces...")
    behavioral_probe = _identical_context_piece_probe(genre_models)

    # Proof 3: 3x3 Single Pianist Cross Matrix
    pianist_models = [
        ("v3_multigenre_base", fc_base),
        ("piano_yarden", fc_yarden),
        ("piano_huang", fc_huang),
    ]
    pianist_sets = [
        ("yarden_heldout_kreisleriana4", val_yarden),
        ("huang_heldout_beethoven26_2", val_huang),
        ("general_4era_val", val_multigenre),
    ]
    pianist_matrix: dict[str, dict[str, Any]] = {}
    for m_name, fc in pianist_models:
        pianist_matrix[m_name] = {}
        for s_name, rows in pianist_sets:
            print(f"[Proof 3] {m_name:20s} on {s_name} ({len(rows)} windows)...")
            pianist_matrix[m_name][s_name] = _eval_model(fc, m_name, rows)

    genre_eval_in = Path(args.genre_eval_in)
    prior_ablation = json.loads(genre_eval_in.read_text(encoding="utf-8")) if genre_eval_in.is_file() else {}
    prep_path = WORK_DIR / "prepare_summary.json"
    prep_summary = json.loads(prep_path.read_text(encoding="utf-8")) if prep_path.is_file() else {}

    training_reports: dict[str, Any] = {}
    report_paths = {
        "v3_multigenre": base_ckpt / "training_report.json",
        "era_baroque": CKPT_DIR / "era_baroque" / "training_report.json",
        "era_classical": CKPT_DIR / "era_classical" / "training_report.json",
        "era_romantic": CKPT_DIR / "era_romantic" / "training_report.json",
        "era_impressionist": CKPT_DIR / "era_impressionist" / "training_report.json",
        "piano_yarden": yarden_ckpt / "training_report.json",
        "piano_huang": huang_ckpt / "training_report.json",
    }
    for k, rp in report_paths.items():
        if rp.is_file():
            training_reports[k] = json.loads(rp.read_text(encoding="utf-8"))

    payload = {
        "dataset_summary": prep_summary,
        "prior_shared_model_covariate_ablation": prior_ablation,
        "genre_specialist_cross_matrix": genre_matrix,
        "identical_context_behavioral_probe": behavioral_probe,
        "single_pianist_cross_matrix": pianist_matrix,
        "training_reports": training_reports,
    }
    out_path = Path(args.eval_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved full V3 proofs to {out_path}")

    print("\n=== 4x4 Genre Cross Matrix (balanced pinball, lower is better) ===")
    for m_name in genre_matrix:
        vals = " | ".join(f"{g[:4]}={genre_matrix[m_name][g]['balanced_pinball_loss']:.5f}" for g in GENRE_NAMES)
        print(f"  {m_name:20s} | {vals}")

    print("\n=== Identical Context Behavioral Probe (cc64 / ioi_std) ===")
    for p_name, p_res in behavioral_probe.items():
        print(f"  Piece: {p_name}")
        for m_name, metrics in p_res.items():
            print(f"    {m_name:20s} | cc64={metrics['cc64_mean']:.4f} | ioi_std={metrics['ioi_std']:.5f} | art={metrics['art_mean']:.4f}")

    print("\n=== 3x3 Single Pianist Cross Matrix (balanced pinball, lower is better) ===")
    for m_name in pianist_matrix:
        print(
            f"  {m_name:20s} | "
            f"Yarden={pianist_matrix[m_name]['yarden_heldout_kreisleriana4']['balanced_pinball_loss']:.5f} | "
            f"Huang={pianist_matrix[m_name]['huang_heldout_beethoven26_2']['balanced_pinball_loss']:.5f} | "
            f"4Era={pianist_matrix[m_name]['general_4era_val']['balanced_pinball_loss']:.5f}"
        )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="ASAP V3 4 era multi genre and single pianist pipeline.")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--split-eras", action="store_true")
    parser.add_argument("--train-base", action="store_true")
    parser.add_argument("--train-era", action="store_true")
    parser.add_argument("--eval-genre", action="store_true")
    parser.add_argument("--train-pianist", action="store_true")
    parser.add_argument("--eval-pianists", action="store_true")
    parser.add_argument("--eval-all-v3", action="store_true")
    parser.add_argument("--era", type=str, default="baroque", choices=GENRE_NAMES)
    parser.add_argument("--pianist", type=str, default="yarden", choices=("yarden", "huang"))
    parser.add_argument("--base-ckpt", type=str, default=str(DEFAULT_BASE_CKPT))
    parser.add_argument("--ckpt-out", type=str, default=str(DEFAULT_BASE_CKPT))
    parser.add_argument("--yarden-ckpt", type=str, default=str(DEFAULT_YARDEN_CKPT))
    parser.add_argument("--huang-ckpt", type=str, default=str(DEFAULT_HUANG_CKPT))
    parser.add_argument("--genre-eval-in", type=str, default=str(DEFAULT_GENRE_EVAL_OUT))
    parser.add_argument("--eval-out", type=str, default=str(DEFAULT_GENRE_EVAL_OUT))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--weight-decay", type=float, default=3e-2)
    parser.add_argument("--context-zero-prob", type=float, default=0.25)
    parser.add_argument("--freeze-early-blocks", type=int, default=4)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--threads", type=int, default=max(1, os.cpu_count() or 4))
    args = parser.parse_args()

    if args.download:
        stage_download()
    if args.prepare:
        stage_prepare()
    if args.split_eras:
        stage_split_eras()
    if args.train_base:
        stage_train_base(args)
    if args.train_era:
        stage_train_era(args)
    if args.eval_genre:
        stage_eval_genre(args)
    if args.train_pianist:
        stage_train_pianist(args)
    if args.eval_pianists:
        stage_eval_pianists(args)
    if args.eval_all_v3:
        stage_eval_all_v3(args)


if __name__ == "__main__":
    main()

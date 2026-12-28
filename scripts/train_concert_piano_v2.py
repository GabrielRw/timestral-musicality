"""Download, align, fine tune, and benchmark Timestral 5M V2 on the full expressive ASAP corpus."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import struct
import time
import urllib.parse
import urllib.request
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path
from typing import Any

from sheet2midi.ingest.musicxml import load_musicxml
from sheet2midi.midi.smf import decode_midi_notes, decode_vlq, parse_midi
from sheet2midi.realize.dynamics import DynamicCurvePlanner
from sheet2midi.realize.tempo import TempoMap
from sheet2midi.realize.timeline import build_play_notes, unroll_part_measures
from sheet2midi.realize import timestral_curves as tc_mod
from sheet2midi.train.finetune_timestral import finetune_timestral

REPO_DIR = Path(__file__).resolve().parents[1]
OLD_WORK_DIR = Path("/tmp/asap_concert_piano")
OLD_META_PATH = OLD_WORK_DIR / "metadata.csv"
OLD_RAW_DIR = OLD_WORK_DIR / "raw"

WORK_DIR = Path("/tmp/asap_concert_v2")
RAW_DIR = WORK_DIR / "raw"
META_PATH = WORK_DIR / "metadata.csv"
DEFAULT_DS_DIR = WORK_DIR / "dataset"
ROMANTIC_DS_DIR = WORK_DIR / "dataset_romantic"
ZEROSHOT_CACHE_PATH = WORK_DIR / "eval_zeroshot.json"
DEFAULT_CKPT_OUT = REPO_DIR / "checkpoints" / "piano-concert-v2"
DEFAULT_EVAL_OUT = REPO_DIR / "results" / "concert_piano_v2_eval.json"

META_URL = "https://raw.githubusercontent.com/fosfrancesco/asap-dataset/master/metadata.csv"
RAW_BASE = "https://raw.githubusercontent.com/fosfrancesco/asap-dataset/master/"

REQUIRED_COLS = (
    "xml_score",
    "midi_score",
    "midi_score_annotations",
    "midi_performance",
    "performance_annotations",
)

VAL_FOLDERS: tuple[str, ...] = (
    "Schumann/Arabeske",
    "Chopin/Berceuse_op_57",
    "Ravel/Pavane",
    "Rachmaninoff/Preludes_op_23/4",
    "Schubert/Piano_Sonatas/664-2",
    "Beethoven/Piano_Sonatas/26-2",
)

EXPRESSIVE_COMPOSERS: set[str] = {
    "Chopin",
    "Schumann",
    "Schubert",
    "Rachmaninoff",
    "Debussy",
    "Ravel",
    "Liszt",
    "Beethoven",
    "Mozart",
    "Scriabin",
    "Balakirev",
    "Brahms",
    "Prokofiev",
    "Haydn",
}

V2_TARGET_NAMES: tuple[str, ...] = (
    "log_ioi_ratio",
    "onset_micro_offset",
    "melody_velocity_residual",
    "articulation_ratio",
    "accomp_velocity_residual",
    "hand_asynchrony",
    "cc64_pedal_depth",
)

MAX_PERFS_PER_PIECE = 4
CONTEXT_LEN = 96
HORIZON_LEN = 32
STRIDE = 24
MAX_TRAIN_WINDOWS = 6000
MAX_ROMANTIC_WINDOWS = 4000
MAX_VAL_WINDOWS = 500
PREPARE_WORKERS = 6
DOWNLOAD_WORKERS = 16


def _clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def _std(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    m = sum(vals) / len(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))


def _rms(vals: list[float]) -> float:
    if not vals:
        return 0.0
    return math.sqrt(sum(v * v for v in vals) / len(vals))


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = min(len(xs), len(ys))
    if n < 2:
        return 0.0
    mx = sum(xs[:n]) / n
    my = sum(ys[:n]) / n
    vx = sum((x - mx) ** 2 for x in xs[:n])
    vy = sum((y - my) ** 2 for y in ys[:n])
    if vx < 1e-12 or vy < 1e-12:
        return 0.0
    cov = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    return cov / math.sqrt(vx * vy)


def _load_metadata() -> list[dict[str, str]]:
    if OLD_META_PATH.is_file() and not META_PATH.is_file():
        META_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(OLD_META_PATH, META_PATH)
    elif not META_PATH.is_file():
        META_PATH.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(META_URL, headers={"User-Agent": "timestral-musicality/2.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            META_PATH.write_bytes(resp.read())
    with META_PATH.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _is_complete(row: dict[str, str]) -> bool:
    return all(bool(row.get(c, "").strip()) for c in REQUIRED_COLS)


def _select_rows(rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    val_set = set(VAL_FOLDERS)
    train_by_folder: dict[str, list[dict[str, str]]] = {}
    val_by_folder: dict[str, list[dict[str, str]]] = {}

    for r in rows:
        if not _is_complete(r):
            continue
        folder = r.get("folder", "").strip()
        composer = r.get("composer", "").strip()
        if folder in val_set:
            val_by_folder.setdefault(folder, []).append(r)
        elif composer in EXPRESSIVE_COMPOSERS:
            train_by_folder.setdefault(folder, []).append(r)

    train_rows: list[dict[str, str]] = []
    for folder in sorted(train_by_folder):
        items = sorted(train_by_folder[folder], key=lambda x: x["midi_performance"])
        train_rows.extend(items[:MAX_PERFS_PER_PIECE])

    val_rows: list[dict[str, str]] = []
    for folder in VAL_FOLDERS:
        items = sorted(val_by_folder.get(folder, []), key=lambda x: x["midi_performance"])
        val_rows.extend(items[:MAX_PERFS_PER_PIECE])

    return train_rows, val_rows


def _fetch_one(rel: str) -> tuple[str, str]:
    dest = RAW_DIR / rel
    if dest.is_file() and dest.stat().st_size > 0:
        return rel, "exists"
    dest.parent.mkdir(parents=True, exist_ok=True)
    cached = OLD_RAW_DIR / rel
    if cached.is_file() and cached.stat().st_size > 0:
        shutil.copy2(cached, dest)
        return rel, "copied"
    quoted = urllib.parse.quote(rel, safe="/")
    url = RAW_BASE + quoted
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "timestral-musicality/2.0"})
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
    train_rows, val_rows = _select_rows(rows)
    train_folders = len({r["folder"] for r in train_rows})
    val_folders = len({r["folder"] for r in val_rows})
    print(
        f"Selected {len(train_rows)} train perfs ({train_folders} works) and "
        f"{len(val_rows)} val perfs ({val_folders} works)"
    )

    rel_paths: set[str] = set()
    for r in train_rows + val_rows:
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
            if done % 150 == 0 or done == len(ordered):
                print(
                    f"  Progress {done}/{len(ordered)} "
                    f"(exists={counts['exists']}, copied={counts['copied']}, "
                    f"downloaded={counts['downloaded']}, errors={counts['error']})"
                )

    if errors:
        print(f"Download warnings ({len(errors)} failures):")
        for rel, err in errors[:10]:
            print(f"  WARN {rel}: {err}")
    print(f"Download stage complete: {counts}")


def _parse_annotations(path: Path) -> list[float]:
    beats: list[float] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s:
            continue
        parts = s.split("\t")
        try:
            beats.append(float(parts[0]))
        except ValueError:
            continue
    return beats


def _seconds_to_quarters(sec: float, ppq: int, tempo_changes: list[dict[str, Any]]) -> float:
    if sec <= 0.0:
        return 0.0
    changes = sorted(((int(c["tick"]), float(c["bpm"])) for c in tempo_changes), key=lambda x: x[0])
    if not changes:
        changes = [(0, 120.0)]
    elif changes[0][0] > 0:
        changes.insert(0, (0, 120.0))
    elapsed = 0.0
    for i, (ev_tick, bpm) in enumerate(changes):
        q0 = ev_tick / max(1, ppq)
        sec_per_q = 60.0 / max(1.0, bpm)
        if i + 1 < len(changes):
            q1 = changes[i + 1][0] / max(1, ppq)
            seg_sec = (q1 - q0) * sec_per_q
            if elapsed + seg_sec >= sec:
                return q0 + (sec - elapsed) / sec_per_q
            elapsed += seg_sec
        else:
            return q0 + (sec - elapsed) / sec_per_q
    return sec * 2.0


def _tick_to_seconds(tick: int, ppq: int, tempo_changes: list[dict[str, Any]]) -> float:
    if tick <= 0 or ppq <= 0:
        return 0.0
    changes = sorted(((int(c["tick"]), float(c["bpm"])) for c in tempo_changes), key=lambda x: x[0])
    if not changes:
        changes = [(0, 120.0)]
    elif changes[0][0] > 0:
        changes.insert(0, (0, 120.0))
    sec = 0.0
    for i, (ev_tick, bpm) in enumerate(changes):
        if ev_tick >= tick:
            break
        next_tick = changes[i + 1][0] if i + 1 < len(changes) else tick
        seg_end = min(tick, next_tick)
        if seg_end > ev_tick:
            sec += ((seg_end - ev_tick) / ppq) * (60.0 / max(1.0, bpm))
    return sec


def _decode_midi_cc64(
    midi_bytes: bytes,
    ppq: int,
    tempo_changes: list[dict[str, Any]],
) -> list[tuple[float, int]]:
    """Decode raw SMF CC64 sustain pedal events into sorted (perf_seconds, value) pairs."""
    if len(midi_bytes) < 14 or midi_bytes[:4] != b"MThd":
        raise ValueError("Invalid MIDI header")
    hdr_len, _, ntrks, _ = struct.unpack(">IHHH", midi_bytes[4:14])
    pos = 8 + hdr_len
    raw_events: list[tuple[int, int, int]] = []
    seq = 0

    for _ in range(ntrks):
        if pos + 8 > len(midi_bytes):
            break
        chunk_id, chunk_len = struct.unpack(">4sI", midi_bytes[pos : pos + 8])
        pos += 8
        chunk_end = min(len(midi_bytes), pos + chunk_len)
        if chunk_id != b"MTrk":
            pos = chunk_end
            continue

        cur_tick = 0
        running_status = 0
        while pos < chunk_end:
            delta, pos = decode_vlq(midi_bytes, pos)
            cur_tick += delta
            if pos >= chunk_end:
                break
            status = midi_bytes[pos]
            if status & 0x80:
                pos += 1
                if status < 0xF0:
                    running_status = status
                elif status < 0xF8:
                    # System common messages clear running status per SMF specification
                    running_status = 0
            else:
                if running_status == 0:
                    break
                status = running_status

            if status == 0xFF:
                if pos >= chunk_end:
                    break
                meta_type = midi_bytes[pos]
                pos += 1
                m_len, pos = decode_vlq(midi_bytes, pos)
                pos += m_len
                if meta_type == 0x2F:
                    break
            elif status in (0xF0, 0xF7):
                sx_len, pos = decode_vlq(midi_bytes, pos)
                pos += sx_len
            elif status >= 0xF8:
                # System real time single byte message
                continue
            elif status in (0xF1, 0xF3):
                pos += 1
            elif status == 0xF2:
                pos += 2
            elif status >= 0xF0:
                continue
            else:
                msg_type = status & 0xF0
                if msg_type in (0xC0, 0xD0):
                    pos += 1
                else:
                    if pos + 1 >= chunk_end:
                        break
                    d1 = midi_bytes[pos]
                    d2 = midi_bytes[pos + 1]
                    pos += 2
                    if msg_type == 0xB0 and d1 == 64:
                        raw_events.append((cur_tick, seq, int(d2)))
                        seq += 1
        pos = chunk_end

    raw_events.sort(key=lambda e: (e[0], e[1]))
    out: list[tuple[float, int]] = []
    for tick, _, val in raw_events:
        out.append((_tick_to_seconds(tick, ppq, tempo_changes), max(0, min(127, val))))
    return out


def _piecewise_interp(xs: list[float], ys: list[float], x: float) -> float:
    if not xs:
        return 0.0
    if x <= xs[0]:
        if len(xs) >= 2 and xs[1] > xs[0]:
            return ys[0] + (x - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0])
        return ys[0]
    if x >= xs[-1]:
        if len(xs) >= 2 and xs[-1] > xs[-2]:
            return ys[-1] + (x - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
        return ys[-1]
    idx = bisect_right(xs, x) - 1
    x0, x1 = xs[idx], xs[idx + 1]
    y0, y1 = ys[idx], ys[idx + 1]
    frac = (x - x0) / max(1e-6, x1 - x0)
    return y0 + frac * (y1 - y0)


def _rolling_median(vals: list[float], radius: int) -> list[float]:
    n = len(vals)
    out: list[float] = []
    for i in range(n):
        lo = max(0, i - radius)
        hi = min(n, i + radius + 1)
        win = sorted(vals[lo:hi])
        out.append(win[len(win) // 2])
    return out


def _smooth(vals: list[float], radius: int = 1) -> list[float]:
    if len(vals) < 3 or radius <= 0:
        return list(vals)
    out: list[float] = []
    for i in range(len(vals)):
        lo = max(0, i - radius)
        hi = min(len(vals), i + radius + 1)
        out.append(sum(vals[lo:hi]) / (hi - lo))
    return out


def _interp_grid(
    samples: list[tuple[float, float]],
    n_steps: int,
    step_f: float,
    default_val: float = 0.0,
) -> list[float]:
    if not samples:
        return [default_val] * n_steps
    ordered = sorted(samples, key=lambda x: x[0])
    xs = [s[0] for s in ordered]
    ys = [s[1] for s in ordered]
    out: list[float] = []
    for i in range(n_steps):
        q = i * step_f
        if q <= xs[0]:
            out.append(ys[0])
        elif q >= xs[-1]:
            out.append(ys[-1])
        else:
            idx = bisect_right(xs, q) - 1
            span = max(1e-6, xs[idx + 1] - xs[idx])
            out.append(ys[idx] + ((q - xs[idx]) / span) * (ys[idx + 1] - ys[idx]))
    return out


def _step_hold_grid(samples: list[tuple[float, float]], n_steps: int, step_f: float) -> list[float]:
    if not samples:
        return [0.0] * n_steps
    ordered = sorted(samples, key=lambda x: x[0])
    out: list[float] = []
    idx = 0
    cur_val = 0.0
    for i in range(n_steps):
        q = i * step_f
        while idx < len(ordered) and ordered[idx][0] <= q:
            cur_val = ordered[idx][1]
            idx += 1
        out.append(cur_val)
    return out


def _wait_for_v2_covariates(timeout_s: float = 120.0) -> Any:
    import importlib

    deadline = time.time() + timeout_s
    while True:
        importlib.reload(tc_mod)
        fn = getattr(tc_mod, "extract_v2_covariates", None)
        if callable(fn):
            return fn
        if time.time() >= deadline:
            raise RuntimeError("Timed out waiting for extract_v2_covariates in sheet2midi.realize.timestral_curves")
        print("Waiting for extract_v2_covariates in sheet2midi.realize.timestral_curves...")
        time.sleep(3.0)


def _process_folder(args: tuple[str, str, list[dict[str, str]]]) -> dict[str, Any]:
    split, folder, folder_rows = args
    extract_v2_covariates = getattr(tc_mod, "extract_v2_covariates", None)
    if extract_v2_covariates is None:
        raise RuntimeError("extract_v2_covariates is not available in worker process")

    score_cache: dict[str, dict[str, Any] | None] = {}
    perf_results: list[dict[str, Any]] = []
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

        aligned = _align_asap_v2(row, cached, extract_v2_covariates)
        if aligned is None:
            skipped += 1
            continue
        perf_results.append(aligned)

    return {"split": split, "folder": folder, "perfs": perf_results, "skipped": skipped}


def _align_asap_v2(
    row: dict[str, str],
    cached_score: dict[str, Any],
    extract_v2_covariates: Any,
) -> dict[str, Any] | None:
    perf_midi_path = RAW_DIR / row["midi_performance"].strip()
    perf_ann_path = RAW_DIR / row["performance_annotations"].strip()
    score_ann_path = RAW_DIR / row["midi_score_annotations"].strip()
    score_midi_path = RAW_DIR / row["midi_score"].strip()
    if not all(p.is_file() for p in (perf_midi_path, perf_ann_path, score_ann_path, score_midi_path)):
        return None

    score_beats_s = _parse_annotations(score_ann_path)
    perf_beats_s = _parse_annotations(perf_ann_path)
    if len(score_beats_s) != len(perf_beats_s) or len(score_beats_s) < 24:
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
    if len(clean_q) < 24:
        return None

    total_q = float(cached_score["total_q"])
    beat_span = clean_q[-1] - clean_q[0]
    ratio = beat_span / max(1.0, total_q)
    if not (0.85 <= ratio <= 1.15):
        return None

    # Channel 0: beat to beat log_ioi_ratio centered against rolling median radius 16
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
        async_interp = _smooth(_interp_grid(async_samples, n_steps, step_f, 0.0), radius=1)
        async_grid: list[float | None] = async_interp
        style_hand_asynchrony = _clamp(_rms(async_interp) / 0.025, 0.0, 2.0)
    else:
        async_grid = [None] * n_steps
        style_hand_asynchrony = 0.5

    has_cc64 = len(cc64_events) >= 10
    if has_cc64:
        cc64_q_samples = [
            (_piecewise_interp(clean_pt, clean_q, t_cc), _clamp(val / 127.0, 0.0, 1.0))
            for t_cc, val in cc64_events
        ]
        cc64_vals = _step_hold_grid(cc64_q_samples, n_steps, step_f)
        cc64_grid: list[float | None] = cc64_vals
        style_pedal_bloom = _clamp(_mean(cc64_vals), 0.0, 1.0)
    else:
        cc64_grid = [None] * n_steps
        style_pedal_bloom = 0.65

    style_rubato_depth = _clamp(_std(log_ioi_grid) / 0.09, 0.2, 2.0)
    style_dynamic_range = _clamp(_std(vel_grid) / 0.45, 0.2, 2.0)
    style_profile = (
        style_rubato_depth,
        style_dynamic_range,
        style_hand_asynchrony,
        style_pedal_bloom,
    )

    cov_cont, cov_cat = extract_v2_covariates(
        cached_score["play_notes"],
        cached_score["slur_spans"],
        cached_score["dyn"],
        cached_score["tm"],
        cached_score["total_q_frac"],
        instrument="piano",
        style_id=1,
        step_quarters=step_q,
        style_profile=style_profile,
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

    starts = list(range(0, n_steps - win_len + 1, STRIDE))
    if starts[-1] != n_steps - win_len:
        starts.append(n_steps - win_len)

    windows: list[dict[str, Any]] = []
    piece_id = row["folder"].strip()
    composer = row["composer"].strip()
    perf_id = row["midi_performance"].strip()
    for s in starts:
        c_end = s + CONTEXT_LEN
        h_end = c_end + HORIZON_LEN
        windows.append(
            {
                "piece_id": piece_id,
                "perf_id": perf_id,
                "composer": composer,
                "style_id": 1,
                "context": [[None if v is None else round(v, 5) for v in ch[s:c_end]] for ch in targets],
                "target": [[None if v is None else round(v, 5) for v in ch[c_end:h_end]] for ch in targets],
                "known_covariates": [[round(v, 5) for v in ch[s:h_end]] for ch in cov_cont],
                "categorical_known_covariates": [[int(round(v)) for v in ch[s:h_end]] for ch in cov_cat],
            }
        )

    return {
        "folder": piece_id,
        "perf_id": perf_id,
        "composer": composer,
        "match_rate": match_rate,
        "has_cc64": has_cc64,
        "has_async": has_async,
        "cc64_count": len(cc64_events),
        "async_count": len(async_samples),
        "style_profile": style_profile,
        "expressiveness_rank": style_rubato_depth + style_dynamic_range,
        "windows": windows,
    }


def _cap_balanced(by_piece: dict[str, list[dict[str, Any]]], max_total: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    pools: dict[str, list[dict[str, Any]]] = {}
    for piece_id in sorted(by_piece):
        items = list(by_piece[piece_id])
        rng.shuffle(items)
        pools[piece_id] = items

    total = sum(len(v) for v in pools.values())
    if total <= max_total:
        out: list[dict[str, Any]] = []
        for items in pools.values():
            out.extend(items)
        rng.shuffle(out)
        return out

    # Balanced round robin sampling across works up to max_total
    out = []
    idx = 0
    keys = sorted(pools.keys())
    while len(out) < max_total:
        added_any = False
        for k in keys:
            if idx < len(pools[k]):
                out.append(pools[k][idx])
                added_any = True
                if len(out) >= max_total:
                    break
        if not added_any:
            break
        idx += 1
    rng.shuffle(out)
    return out


def _summarize_split(perfs: list[dict[str, Any]], saved_windows: int, by_piece: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    style_names = ("style_rubato_depth", "style_dynamic_range", "style_hand_asynchrony", "style_pedal_bloom")
    style_stats: dict[str, dict[str, float]] = {}
    for idx, sname in enumerate(style_names):
        vals = [p["style_profile"][idx] for p in perfs]
        if vals:
            style_stats[sname] = {
                "min": round(min(vals), 4),
                "mean": round(sum(vals) / len(vals), 4),
                "max": round(max(vals), 4),
            }
        else:
            style_stats[sname] = {"min": 0.0, "mean": 0.0, "max": 0.0}

    n_perfs = len(perfs)
    rates = [p["match_rate"] for p in perfs]
    cc64_ok = sum(1 for p in perfs if p["has_cc64"])
    async_ok = sum(1 for p in perfs if p["has_async"])
    return {
        "works": len(by_piece),
        "performances": n_perfs,
        "mean_match_rate": round(sum(rates) / max(1, len(rates)), 4),
        "cc64_performances": cc64_ok,
        "cc64_coverage": round(cc64_ok / max(1, n_perfs), 4),
        "hand_async_performances": async_ok,
        "hand_async_coverage": round(async_ok / max(1, n_perfs), 4),
        "raw_windows": sum(len(v) for v in by_piece.values()),
        "saved_windows": saved_windows,
        "style_covariates": style_stats,
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for w in rows:
            fh.write(json.dumps(w, separators=(",", ":")) + "\n")


def stage_prepare() -> dict[str, Any]:
    _wait_for_v2_covariates()
    rows = _load_metadata()
    train_rows, val_rows = _select_rows(rows)

    tasks: list[tuple[str, str, list[dict[str, str]]]] = []
    for split, split_rows in (("train", train_rows), ("val", val_rows)):
        by_folder: dict[str, list[dict[str, str]]] = {}
        for r in split_rows:
            by_folder.setdefault(r["folder"].strip(), []).append(r)
        for folder in sorted(by_folder):
            tasks.append((split, folder, by_folder[folder]))

    print(f"Preparing {len(tasks)} works across {PREPARE_WORKERS} worker processes...")
    train_perfs: list[dict[str, Any]] = []
    val_perfs: list[dict[str, Any]] = []
    skipped = {"train": 0, "val": 0}

    done = 0
    with ProcessPoolExecutor(max_workers=PREPARE_WORKERS) as pool:
        for res in pool.map(_process_folder, tasks):
            done += 1
            split = res["split"]
            skipped[split] += res["skipped"]
            if split == "train":
                train_perfs.extend(res["perfs"])
            else:
                val_perfs.extend(res["perfs"])
            if done % 20 == 0 or done == len(tasks):
                print(
                    f"  Processed {done}/{len(tasks)} works "
                    f"(train_ok={len(train_perfs)}, val_ok={len(val_perfs)}, "
                    f"skip_tr={skipped['train']}, skip_val={skipped['val']})"
                )

    train_by_piece: dict[str, list[dict[str, Any]]] = {}
    for p in train_perfs:
        train_by_piece.setdefault(p["folder"], []).extend(p["windows"])
    val_by_piece: dict[str, list[dict[str, Any]]] = {}
    for p in val_perfs:
        val_by_piece.setdefault(p["folder"], []).extend(p["windows"])

    train_capped = _cap_balanced(train_by_piece, MAX_TRAIN_WINDOWS, seed=42)
    val_capped = _cap_balanced(val_by_piece, MAX_VAL_WINDOWS, seed=99)

    _write_jsonl(DEFAULT_DS_DIR / "train.jsonl", train_capped)
    _write_jsonl(DEFAULT_DS_DIR / "val.jsonl", val_capped)

    full_stats = {
        "context_len": CONTEXT_LEN,
        "horizon_len": HORIZON_LEN,
        "stride": STRIDE,
        "target_channels": list(V2_TARGET_NAMES),
        "skipped": skipped,
        "train": _summarize_split(train_perfs, len(train_capped), train_by_piece),
        "val": _summarize_split(val_perfs, len(val_capped), val_by_piece),
    }
    (DEFAULT_DS_DIR / "stats.json").write_text(json.dumps(full_stats, indent=2) + "\n", encoding="utf-8")

    # Romantic expressive subset: top 45% ranked by style_rubato_depth + style_dynamic_range
    ranked = sorted(train_perfs, key=lambda p: p["expressiveness_rank"], reverse=True)
    keep_n = max(1, int(math.ceil(0.45 * len(ranked))))
    romantic_perfs = ranked[:keep_n]
    rom_by_piece: dict[str, list[dict[str, Any]]] = {}
    for p in romantic_perfs:
        rom_by_piece.setdefault(p["folder"], []).extend(p["windows"])
    rom_capped = _cap_balanced(rom_by_piece, MAX_ROMANTIC_WINDOWS, seed=77)

    _write_jsonl(ROMANTIC_DS_DIR / "train.jsonl", rom_capped)
    _write_jsonl(ROMANTIC_DS_DIR / "val.jsonl", val_capped)

    rom_stats = {
        "context_len": CONTEXT_LEN,
        "horizon_len": HORIZON_LEN,
        "stride": STRIDE,
        "target_channels": list(V2_TARGET_NAMES),
        "selection": "top 45 percent by style_rubato_depth + style_dynamic_range",
        "rank_cutoff": round(romantic_perfs[-1]["expressiveness_rank"], 4) if romantic_perfs else 0.0,
        "train": _summarize_split(romantic_perfs, len(rom_capped), rom_by_piece),
        "val": _summarize_split(val_perfs, len(val_capped), val_by_piece),
    }
    (ROMANTIC_DS_DIR / "stats.json").write_text(json.dumps(rom_stats, indent=2) + "\n", encoding="utf-8")

    summary = {"dataset": full_stats, "dataset_romantic": rom_stats}
    print(json.dumps(summary, indent=2))
    return summary


def stage_train(args: argparse.Namespace) -> dict[str, Any]:
    import inspect
    import torch

    torch.set_num_threads(max(1, int(args.threads)))
    ds_dir = Path(args.dataset_dir)
    ckpt_out = Path(args.ckpt_out)

    kwargs: dict[str, Any] = {
        "base_model": "timestral-5m",
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "weight_decay": 2e-2,
        "smooth_weight": float(args.smooth_weight),
        "style_dropout": 0.15,
        "context_noise": 0.03,
        "warmup_epochs": 1,
        "patience": 4,
        "device": "cpu",
        "seed": 42,
    }
    sig = inspect.signature(finetune_timestral)
    optional_map = {
        "std_weight": float(args.std_weight),
        "slope_weight": float(args.slope_weight),
        "style_cov_dropout": float(args.style_cov_dropout),
    }
    for k, v in optional_map.items():
        if k in sig.parameters:
            kwargs[k] = v
        elif v != 0.0:
            print(f"  WARN finetune_timestral does not accept {k}={v}; skipping arg")

    report = finetune_timestral(ds_dir, ckpt_out, **kwargs)
    print("Training report:", json.dumps(report, indent=2))
    return report


def _eval_model_v2(model_id: str, val_rows: list[dict[str, Any]], device: str) -> dict[str, Any]:
    import numpy as np
    import torch
    from sheet2midi.realize.timestral_curves import (
        CHANNEL_SCALES,
        TARGET_CHANNEL_NAMES,
        V2_CHANNEL_SCALES,
        V2_TARGET_CHANNEL_NAMES,
        load_timestral_forecaster,
        resolve_timestral_model_id,
    )
    from sheet2midi.train.finetune_timestral import _to_float_tensor, musical_pinball_smoothness_loss

    forecaster = load_timestral_forecaster(model_id, device=device)
    q_levels = tuple(forecaster.quantile_levels)
    q10_level = min(q_levels, key=lambda lv: abs(lv - 0.1))
    q90_level = min(q_levels, key=lambda lv: abs(lv - 0.9))

    n_ch = len(val_rows[0]["target"])
    if n_ch == len(V2_TARGET_CHANNEL_NAMES):
        ch_names = list(V2_TARGET_CHANNEL_NAMES)
        scales: tuple[float, ...] | None = V2_CHANNEL_SCALES
    else:
        ch_names = list(TARGET_CHANNEL_NAMES[:n_ch])
        if len(ch_names) < n_ch:
            ch_names = list(V2_TARGET_NAMES[:n_ch])
        scales = CHANNEL_SCALES[:n_ch] if len(CHANNEL_SCALES) >= n_ch else None
    balanced_losses: list[float] = []
    raw_losses: list[float] = []
    cov_hits = 0
    cov_total = 0
    ch_preds: list[list[float]] = [[] for _ in range(n_ch)]
    ch_tgts: list[list[float]] = [[] for _ in range(n_ch)]

    for row in val_rows:
        ctx = np.asarray([row["context"]], dtype=np.float32)
        known = np.asarray([row["known_covariates"]], dtype=np.float32)
        cat_known = np.asarray([row["categorical_known_covariates"]], dtype=np.float32)
        tgt_raw = row["target"]
        pred_len = len(tgt_raw[0])
        fc = forecaster.forecast(
            ctx,
            prediction_length=pred_len,
            known_covariates=known,
            categorical_known_covariates=cat_known,
            symmetric_averaging=False,
            clip_nonnegative=False,
        )
        pred_q = fc.quantiles.detach().to(dtype=torch.float32)
        tgt_t = _to_float_tensor(torch, [tgt_raw], pred_q.device)
        bal_loss = musical_pinball_smoothness_loss(
            pred_q, tgt_t, q_levels, smooth_weight=0.0, channel_scales=scales
        )
        raw_loss = musical_pinball_smoothness_loss(
            pred_q, tgt_t, q_levels, smooth_weight=0.0, channel_scales=None
        )
        balanced_losses.append(float(bal_loss.item()))
        raw_losses.append(float(raw_loss.item()))

        med = fc.median.detach().cpu().numpy()[0]
        q10 = fc.quantile(q10_level).detach().cpu().numpy()[0]
        q90 = fc.quantile(q90_level).detach().cpu().numpy()[0]
        for c_idx in range(min(n_ch, med.shape[0])):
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
        else:
            mae = 0.0
            corr = 0.0
            pred_std = 0.0
            tgt_std = 0.0
            std_ratio = 0.0
        per_channel[cname] = {
            "mae": round(mae, 5),
            "pearson_r": round(corr, 4),
            "pred_std": round(pred_std, 5),
            "tgt_std": round(tgt_std, 5),
            "std_ratio": round(std_ratio, 4),
            "samples": len(ps),
        }

    return {
        "model": resolve_timestral_model_id(model_id),
        "val_windows": len(val_rows),
        "balanced_pinball_loss": round(sum(balanced_losses) / max(1, len(balanced_losses)), 5),
        "raw_pinball_loss": round(sum(raw_losses) / max(1, len(raw_losses)), 5),
        "q10_q90_coverage": round(cov_hits / max(1, cov_total), 4),
        "channels": per_channel,
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_eval(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    torch.set_num_threads(max(1, int(args.threads)))
    ds_dir = Path(args.dataset_dir)
    val_path = ds_dir / "val.jsonl"
    ckpt_out = Path(args.ckpt_out)
    eval_out = Path(args.eval_out)

    val_rows: list[dict[str, Any]] = []
    with val_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                val_rows.append(json.loads(s))
    if not val_rows:
        raise ValueError(f"No validation windows found in {val_path}")

    val_sha = _file_sha256(val_path)
    zs: dict[str, Any] | None = None
    if ZEROSHOT_CACHE_PATH.is_file():
        try:
            cached = json.loads(ZEROSHOT_CACHE_PATH.read_text(encoding="utf-8"))
            if cached.get("val_sha256") == val_sha and cached.get("val_windows") == len(val_rows):
                zs = cached["metrics"]
                print(f"Loaded cached zero shot baseline from {ZEROSHOT_CACHE_PATH}")
        except Exception:
            zs = None

    if zs is None:
        print(f"Evaluating zero shot timestral-5m on {len(val_rows)} val windows...")
        zs = _eval_model_v2("timestral-5m", val_rows, "cpu")
        ZEROSHOT_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        ZEROSHOT_CACHE_PATH.write_text(
            json.dumps({"val_sha256": val_sha, "val_windows": len(val_rows), "metrics": zs}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Cached zero shot baseline to {ZEROSHOT_CACHE_PATH}")

    print(f"Evaluating checkpoint {ckpt_out} on {len(val_rows)} val windows...")
    ft = _eval_model_v2(str(ckpt_out), val_rows, "cpu")

    stats_path = ds_dir / "stats.json"
    ds_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}
    payload = {
        "dataset_dir": str(ds_dir),
        "checkpoint_dir": str(ckpt_out),
        "dataset_stats": ds_stats,
        "val_pieces": list(VAL_FOLDERS),
        "zero_shot_5m": zs,
        "finetuned_v2": ft,
        "balanced_pinball_delta": round(ft["balanced_pinball_loss"] - zs["balanced_pinball_loss"], 5),
        "raw_pinball_delta": round(ft["raw_pinball_loss"] - zs["raw_pinball_loss"], 5),
    }
    eval_out.parent.mkdir(parents=True, exist_ok=True)
    eval_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved evaluation to {eval_out}")
    print(json.dumps({"zero_shot_5m": zs, "finetuned_v2": ft}, indent=2))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="ASAP V2 concert piano dataset, training, and evaluation pipeline.")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--dataset-dir", type=str, default=str(DEFAULT_DS_DIR))
    parser.add_argument("--ckpt-out", type=str, default=str(DEFAULT_CKPT_OUT))
    parser.add_argument("--eval-out", type=str, default=str(DEFAULT_EVAL_OUT))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--std-weight", type=float, default=0.0)
    parser.add_argument("--slope-weight", type=float, default=0.0)
    parser.add_argument("--smooth-weight", type=float, default=0.15)
    parser.add_argument("--style-cov-dropout", type=float, default=0.25)
    parser.add_argument("--threads", type=int, default=max(1, os.cpu_count() or 4))
    args = parser.parse_args()

    run_all = not (args.download or args.prepare or args.train or args.eval)
    if run_all or args.download:
        stage_download()
    if run_all or args.prepare:
        stage_prepare()
    if run_all or args.train:
        stage_train(args)
    if run_all or args.eval:
        stage_eval(args)


if __name__ == "__main__":
    main()

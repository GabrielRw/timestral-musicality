"""Download, align, fine tune, and benchmark Timestral 5M on real ASAP concert pianist MIDI."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import urllib.request
from bisect import bisect_right
from fractions import Fraction
from pathlib import Path
from typing import Any

from sheet2midi.ingest.musicxml import load_musicxml
from sheet2midi.midi.smf import decode_midi_notes, parse_midi
from sheet2midi.realize.dynamics import DynamicCurvePlanner
from sheet2midi.realize.tempo import TempoMap
from sheet2midi.realize.timeline import build_play_notes, unroll_part_measures
from sheet2midi.realize.timestral_curves import extract_rich_covariates
from sheet2midi.train.finetune_timestral import _eval_one_model, finetune_timestral

REPO_DIR = Path(__file__).resolve().parents[1]
WORK_DIR = Path("/tmp/asap_concert_piano")
RAW_DIR = WORK_DIR / "raw"
DS_DIR = WORK_DIR / "dataset"
META_URL = "https://raw.githubusercontent.com/fosfrancesco/asap-dataset/master/metadata.csv"
RAW_BASE = "https://raw.githubusercontent.com/fosfrancesco/asap-dataset/master/"
CKPT_OUT = REPO_DIR / "checkpoints" / "piano-concert"
SYNTH_CKPT = REPO_DIR / "checkpoints" / "piano-romantic"
EVAL_OUT = REPO_DIR / "results" / "concert_piano_eval.json"

TRAIN_FOLDERS: tuple[str, ...] = (
    "Schubert/Impromptu_op.90_D.899/1",
    "Schubert/Impromptu_op.90_D.899/3",
    "Schubert/Impromptu_op142/3",
    "Schubert/Piano_Sonatas/664-1",
    "Schubert/Piano_Sonatas/894-2",
    "Schubert/Moment_Musical_no_1",
    "Schubert/Moment_musical_no_3",
    "Chopin/Barcarolle",
    "Chopin/Ballades/1",
    "Chopin/Ballades/2",
    "Chopin/Ballades/3",
    "Chopin/Etudes_op_10/3",
    "Chopin/Etudes_op_25/1",
    "Chopin/Sonata_3/3rd",
    "Schumann/Kreisleriana/2",
    "Schumann/Kreisleriana/4",
    "Schumann/Kreisleriana/6",
    "Rachmaninoff/Preludes_op_23/6",
    "Rachmaninoff/Preludes_op_32/5",
    "Rachmaninoff/Preludes_op_32/10",
    "Debussy/Images_Book_1/1_Reflets_dans_lEau",
    "Ravel/Miroirs/3_Une_Barque",
    "Liszt/Annees_de_pelerinage_2/1_Gondoliera",
    "Liszt/Concert_Etude_S145/1",
    "Mozart/Piano_Sonatas/12-2",
    "Beethoven/Piano_Sonatas/11-2",
    "Beethoven/Piano_Sonatas/17-2",
    "Beethoven/Piano_Sonatas/24-2",
)

VAL_FOLDERS: tuple[str, ...] = (
    "Schumann/Arabeske",
    "Chopin/Berceuse_op_57",
    "Ravel/Pavane",
    "Rachmaninoff/Preludes_op_23/4",
    "Schubert/Piano_Sonatas/664-2",
    "Beethoven/Piano_Sonatas/26-2",
)

MAX_PERFS_PER_PIECE = 3
CONTEXT_LEN = 48
HORIZON_LEN = 24
STRIDE = 16
MAX_TRAIN_WINDOWS = 3200
MAX_VAL_WINDOWS = 600


def _clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def _download_file(url: str, dest: Path) -> bool:
    if dest.is_file() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "timestral-musicality/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            dest.write_bytes(resp.read())
        return True
    except Exception as exc:
        print(f"  WARN download failed {url}: {exc}")
        return False


def _load_metadata() -> list[dict[str, str]]:
    meta_path = WORK_DIR / "metadata.csv"
    if not meta_path.is_file():
        local_tmp = Path("/tmp/asap_metadata.csv")
        if local_tmp.is_file():
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            meta_path.write_bytes(local_tmp.read_bytes())
        else:
            _download_file(META_URL, meta_path)
    with meta_path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _pick_rows(rows: list[dict[str, str]], folders: tuple[str, ...]) -> list[dict[str, str]]:
    by_folder: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        f = r.get("folder", "")
        if f in folders and r.get("xml_score") and r.get("midi_score") and r.get("midi_performance") and r.get("midi_score_annotations") and r.get("performance_annotations"):
            by_folder.setdefault(f, []).append(r)
    chosen: list[dict[str, str]] = []
    for f in folders:
        items = sorted(by_folder.get(f, []), key=lambda x: x["midi_performance"])
        chosen.extend(items[:MAX_PERFS_PER_PIECE])
    return chosen


def stage_download() -> None:
    rows = _load_metadata()
    train_rows = _pick_rows(rows, TRAIN_FOLDERS)
    val_rows = _pick_rows(rows, VAL_FOLDERS)
    all_rows = train_rows + val_rows
    print(f"Downloading ASAP subset: {len(train_rows)} train perf entries, {len(val_rows)} val perf entries")
    downloaded = 0
    for r in all_rows:
        for col in ("xml_score", "midi_score", "midi_score_annotations", "midi_performance", "performance_annotations"):
            rel = r[col].strip()
            if _download_file(RAW_BASE + rel, RAW_DIR / rel):
                downloaded += 1
    print(f"Download stage complete ({downloaded} files verified in {RAW_DIR})")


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


def _interp_grid(samples: list[tuple[float, float]], n_steps: int, step_f: float, default_val: float = 0.0) -> list[float]:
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


def _align_asap_pair(row: dict[str, str], cached_score: dict[str, Any]) -> tuple[list[dict[str, Any]], float] | None:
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
    beat_q = [_seconds_to_quarters(bs, int(s_info["ppq"]), list(s_info.get("tempo_changes") or [])) for bs in score_beats_s]
    # Shift beat_q relative to first score beat if needed and ensure monotonic increasing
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

    # Channel 0: beat to beat log_ioi_ratio centered against 16 beat local median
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
    local_ref_spq = _rolling_median(beat_spq, radius=8)
    log_ioi_samples = [
        (beat_mid_q[i], _clamp(math.log(beat_spq[i] / max(1e-4, local_ref_spq[i])), -0.16, 0.16))
        for i in range(len(beat_spq))
    ]

    # Parse performed piano notes and index by pitch for fast beat guided matching
    p_bytes = perf_midi_path.read_bytes()
    p_info = parse_midi(p_bytes)
    p_ppq = int(p_info["ppq"])
    p_tempos = list(p_info.get("tempo_changes") or [])
    p_notes_raw = decode_midi_notes(p_bytes)
    p_by_pitch: dict[int, list[tuple[float, float, int, int]]] = {}
    for idx_n, pn in enumerate(p_notes_raw):
        t_on = _tick_to_seconds(int(pn["tick_on"]), p_ppq, p_tempos)
        t_off = _tick_to_seconds(int(pn["tick_off"]), p_ppq, p_tempos)
        p_by_pitch.setdefault(int(pn["pitch"]), []).append((t_on, t_off, int(pn["velocity"]), idx_n))

    used_perf_ids: set[int] = set()
    play_notes = cached_score["play_notes"]
    matched_by_onset: dict[float, list[tuple[int, float, float, int, float, float, int]]] = {}
    # tuple: (midi, perf_on, perf_off, vel, expected_on, nom_dur, staff)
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
    for q_on in ordered_onsets:
        group = matched_by_onset[q_on]
        mean_perf_s = sum(x[1] for x in group) / len(group)
        exp_s = group[0][4]
        loc_spq = max(0.15, _piecewise_interp(beat_mid_q, local_ref_spq, q_on))
        raw_micro_q.append((mean_perf_s - exp_s) / loc_spq)

        if has_multi_staff:
            rh_notes = [x for x in group if x[6] == 1]
            if rh_notes:
                top = max(rh_notes, key=lambda x: x[0])
                mel_raw.append((q_on, float(top[3])))
                actual_dur = max(0.02, top[2] - top[1])
                nom_dur = max(0.03, top[5])
                top_art_samples.append((q_on, _clamp(math.log(actual_dur / nom_dur), -0.25, 0.25)))
            else:
                top = None
            acc_notes = [x for x in group if (x[6] >= 2) or (rh_notes and x is not top)]
        else:
            top = max(group, key=lambda x: x[0])
            mel_raw.append((q_on, float(top[3])))
            actual_dur = max(0.02, top[2] - top[1])
            nom_dur = max(0.03, top[5])
            top_art_samples.append((q_on, _clamp(math.log(actual_dur / nom_dur), -0.25, 0.25)))
            acc_notes = [x for x in group if x is not top]

        if acc_notes:
            acc_raw.append((q_on, sum(float(x[3]) for x in acc_notes) / len(acc_notes)))

    if len(mel_raw) < 12:
        return None

    micro_med = _rolling_median(raw_micro_q, radius=2)
    micro_samples = [(ordered_onsets[i], _clamp(raw_micro_q[i] - micro_med[i], -0.05, 0.05)) for i in range(len(ordered_onsets))]
    vel_med = _rolling_median([v for _, v in mel_raw], radius=8)
    vel_samples = [(mel_raw[i][0], _clamp((mel_raw[i][1] - vel_med[i]) / 14.0, -1.0, 1.0)) for i in range(len(mel_raw))]

    cov_cont = cached_score["cov_cont"]
    cov_cat = cached_score["cov_cat"]
    n_steps = len(cov_cont[0])
    step_f = 0.5

    log_ioi_grid = _smooth(_interp_grid(log_ioi_samples, n_steps, step_f, 0.0), radius=1)
    micro_grid = _interp_grid(micro_samples, n_steps, step_f, 0.0)
    vel_grid = _smooth(_interp_grid(vel_samples, n_steps, step_f, 0.0), radius=1)
    art_grid = _smooth(_interp_grid(top_art_samples, n_steps, step_f, 0.0), radius=1)
    if len(acc_raw) >= 12:
        acc_med = _rolling_median([v for _, v in acc_raw], radius=8)
        acc_samples = [(acc_raw[i][0], _clamp((acc_raw[i][1] - acc_med[i]) / 14.0, -1.0, 1.0)) for i in range(len(acc_raw))]
        acc_vel_grid: list[float | None] = _smooth(_interp_grid(acc_samples, n_steps, step_f, 0.0), radius=1)
    else:
        acc_vel_grid = [None] * n_steps
    targets = [log_ioi_grid, micro_grid, vel_grid, art_grid, acc_vel_grid]

    win_len = CONTEXT_LEN + HORIZON_LEN
    if n_steps < win_len:
        return None

    starts = list(range(0, n_steps - win_len + 1, STRIDE))
    if starts[-1] != n_steps - win_len:
        starts.append(n_steps - win_len)

    windows: list[dict[str, Any]] = []
    piece_id = row["folder"]
    composer = row["composer"]
    for s in starts:
        c_end = s + CONTEXT_LEN
        h_end = c_end + HORIZON_LEN
        windows.append(
            {
                "piece_id": piece_id,
                "composer": composer,
                "style_id": 1,
                "context": [[None if v is None else round(v, 5) for v in ch[s:c_end]] for ch in targets],
                "target": [[None if v is None else round(v, 5) for v in ch[c_end:h_end]] for ch in targets],
                "known_covariates": [[round(v, 5) for v in ch[s:h_end]] for ch in cov_cont],
                "categorical_known_covariates": [[int(round(v)) for v in ch[s:h_end]] for ch in cov_cat],
            }
        )
    return windows, match_rate


def _load_score_cached(xml_rel: str, cache: dict[str, Any]) -> dict[str, Any] | None:
    if xml_rel in cache:
        return cache[xml_rel]
    xml_path = RAW_DIR / xml_rel
    if not xml_path.is_file():
        cache[xml_rel] = None
        return None
    try:
        score = load_musicxml(xml_path)
        if not score.parts:
            cache[xml_rel] = None
            return None
        part = score.parts[0]
        unrolled = unroll_part_measures(part.measures)
        play_notes, slur_spans = build_play_notes(part, unrolled)
        if len(play_notes) < 20:
            cache[xml_rel] = None
            return None
        dyn = DynamicCurvePlanner(part, unrolled, default_dynamic="mf")
        tm = TempoMap(score, unrolled)
        cov_cont, cov_cat = extract_rich_covariates(
            play_notes,
            slur_spans,
            dyn,
            tm,
            tm.total_quarters,
            instrument="piano",
            style_id=1,
            step_quarters=Fraction(1, 2),
        )
        entry = {
            "play_notes": play_notes,
            "total_q": tm.total_quarters,
            "cov_cont": cov_cont,
            "cov_cat": cov_cat,
        }
        cache[xml_rel] = entry
        return entry
    except Exception as exc:
        print(f"  WARN score parse failed {xml_rel}: {exc}")
        cache[xml_rel] = None
        return None


def _cap_balanced(by_piece: dict[str, list[dict[str, Any]]], max_total: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    total = sum(len(v) for v in by_piece.values())
    if total <= max_total:
        out: list[dict[str, Any]] = []
        for items in by_piece.values():
            out.extend(items)
        rng.shuffle(out)
        return out
    per_piece_cap = max(12, max_total // max(1, len(by_piece)))
    out = []
    for piece_id in sorted(by_piece):
        items = list(by_piece[piece_id])
        rng.shuffle(items)
        out.extend(items[:per_piece_cap])
    rng.shuffle(out)
    return out[:max_total]


def stage_prepare() -> dict[str, Any]:
    rows = _load_metadata()
    score_cache: dict[str, Any] = {}
    stats: dict[str, Any] = {}
    DS_DIR.mkdir(parents=True, exist_ok=True)

    for split, folders, max_win in (("train", TRAIN_FOLDERS, MAX_TRAIN_WINDOWS), ("val", VAL_FOLDERS, MAX_VAL_WINDOWS)):
        picked = _pick_rows(rows, folders)
        by_piece: dict[str, list[dict[str, Any]]] = {}
        rates: list[float] = []
        perfs_ok = 0
        for r in picked:
            cached = _load_score_cached(r["xml_score"].strip(), score_cache)
            if cached is None:
                continue
            res = _align_asap_pair(r, cached)
            if res is None:
                print(f"  SKIP [{split}] {r['midi_performance']} (alignment/beat span check)")
                continue
            wins, rate = res
            by_piece.setdefault(r["folder"], []).extend(wins)
            rates.append(rate)
            perfs_ok += 1
            print(f"  OK   [{split}] {r['midi_performance']:52s} match={rate:.3f} windows={len(wins)}")

        capped = _cap_balanced(by_piece, max_win, seed=42 if split == "train" else 99)
        out_path = DS_DIR / f"{split}.jsonl"
        with out_path.open("w", encoding="utf-8") as fh:
            for w in capped:
                fh.write(json.dumps(w, separators=(",", ":")) + "\n")
        stats[split] = {
            "pieces": len(by_piece),
            "performances": perfs_ok,
            "mean_match_rate": round(sum(rates) / max(1, len(rates)), 4),
            "raw_windows": sum(len(v) for v in by_piece.values()),
            "saved_windows": len(capped),
        }
        print(f"Split {split}: {stats[split]}")

    (DS_DIR / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def stage_train() -> dict[str, Any]:
    report = finetune_timestral(
        DS_DIR,
        CKPT_OUT,
        base_model="timestral-5m",
        epochs=8,
        batch_size=24,
        lr=1.5e-4,
        weight_decay=2e-2,
        smooth_weight=0.15,
        style_dropout=0.15,
        context_noise=0.03,
        warmup_epochs=1,
        patience=3,
        device="cpu",
        seed=42,
    )
    print("Training report:", json.dumps(report, indent=2))
    return report


def stage_eval() -> dict[str, Any]:
    val_rows: list[dict[str, Any]] = []
    with (DS_DIR / "val.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                val_rows.append(json.loads(s))
    print(f"Evaluating 3 models identically on {len(val_rows)} held out concert pianist windows...")
    zs = _eval_one_model("timestral-5m", val_rows, "cpu")
    print("Zero shot 5M:", json.dumps(zs))
    syn = _eval_one_model(str(SYNTH_CKPT), val_rows, "cpu")
    print("Synthetic piano FT:", json.dumps(syn))
    con = _eval_one_model(str(CKPT_OUT), val_rows, "cpu")
    print("Concert pianist FT:", json.dumps(con))

    payload = {
        "channel_4_role": "accomp_velocity_residual",
        "dataset_stats": json.loads((DS_DIR / "stats.json").read_text(encoding="utf-8")) if (DS_DIR / "stats.json").is_file() else {},
        "train_pieces": list(TRAIN_FOLDERS),
        "val_pieces": list(VAL_FOLDERS),
        "zero_shot_5m": zs,
        "synthetic_piano_ft": syn,
        "concert_pianist_ft": con,
    }
    EVAL_OUT.parent.mkdir(parents=True, exist_ok=True)
    EVAL_OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved evaluation to {EVAL_OUT}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--eval", action="store_true")
    args = parser.parse_args()
    run_all = not (args.download or args.prepare or args.train or args.eval)
    if run_all or args.download:
        stage_download()
    if run_all or args.prepare:
        stage_prepare()
    if run_all or args.train:
        stage_train()
    if run_all or args.eval:
        stage_eval()


if __name__ == "__main__":
    main()

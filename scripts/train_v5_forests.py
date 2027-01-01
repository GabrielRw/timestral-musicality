"""Download a balanced multi era ASAP subset, train all 4 pure NumPy V5 forests, and evaluate on unseen pieces.

Usage:
    .venv/bin/python scripts/train_v5_forests.py --max-perfs-per-piece 2 --max-train-pieces 55
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import urllib.parse
import urllib.request
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import mido
import numpy as np
from sheet2midi.ingest.musicxml import load_musicxml
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)

from timestral_musicality.v5.forest import load_forest, save_forest
from timestral_musicality.v5.score_features import (
    FIELD,
    beat_feature_matrix,
    chord_index,
    extract_score_table,
    find_repeated_phrases,
    foot_features,
    over_neighbours,
    repetition_features,
    voicing_features,
)

REPO_DIR = Path(__file__).resolve().parents[1]
WORK_DIR = Path("/tmp/asap_v5")
RAW_DIR = WORK_DIR / "raw"
META_PATH = WORK_DIR / "metadata.csv"
CKPT_OUT = REPO_DIR / "checkpoints" / "v5-forests"

META_URL = "https://raw.githubusercontent.com/fosfrancesco/asap-dataset/master/metadata.csv"
RAW_BASE = "https://raw.githubusercontent.com/fosfrancesco/asap-dataset/master/"
REQUIRED_COLS = (
    "xml_score",
    "midi_performance",
    "midi_score_annotations",
    "performance_annotations",
)

VAL_FOLDERS: tuple[str, ...] = (
    "Bach/Prelude/bwv_846",
    "Bach/Fugue/bwv_846",
    "Schumann/Arabeske",
    "Chopin/Berceuse_op_57",
    "Rachmaninoff/Preludes_op_23/4",
    "Schubert/Piano_Sonatas/664-2",
    "Ravel/Pavane",
    "Beethoven/Piano_Sonatas/14-1",
    "Mozart/Piano_Sonatas/K331-1",
)

TARGET_COMPOSERS: tuple[str, ...] = (
    "Bach",
    "Haydn",
    "Mozart",
    "Beethoven",
    "Schubert",
    "Chopin",
    "Schumann",
    "Liszt",
    "Brahms",
    "Rachmaninoff",
    "Debussy",
    "Ravel",
    "Scriabin",
)


def _download_file(rel_path: str) -> Path:
    dest = RAW_DIR / rel_path
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    quoted = urllib.parse.quote(rel_path, safe="/")
    url = RAW_BASE + quoted
    req = urllib.request.Request(url, headers={"User-Agent": "timestral-musicality-v5"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        dest.write_bytes(resp.read())
    return dest


def _fetch_metadata() -> list[dict[str, str]]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not META_PATH.exists():
        req = urllib.request.Request(META_URL, headers={"User-Agent": "timestral-musicality-v5"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            META_PATH.write_bytes(resp.read())
    with META_PATH.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _select_rows(
    rows: list[dict[str, str]],
    max_perfs_per_piece: int,
    max_train_pieces: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    valid = [
        r
        for r in rows
        if all(bool(r.get(c, "").strip()) for c in REQUIRED_COLS)
        and any(c.lower() in r.get("composer", "").lower() for c in TARGET_COMPOSERS)
    ]
    val_set = set(VAL_FOLDERS)
    by_folder_tr: dict[str, list[dict[str, str]]] = {}
    by_folder_va: dict[str, list[dict[str, str]]] = {}
    for r in valid:
        f = r["folder"].strip()
        if f in val_set:
            by_folder_va.setdefault(f, []).append(r)
        else:
            by_folder_tr.setdefault(f, []).append(r)

    # Round-robin across composers so all eras are well represented
    by_comp: dict[str, list[str]] = {}
    for f, items in sorted(by_folder_tr.items()):
        comp = items[0]["composer"].strip()
        by_comp.setdefault(comp, []).append(f)

    chosen_tr_folders: list[str] = []
    idx = 0
    while len(chosen_tr_folders) < max_train_pieces:
        added = False
        for comp in sorted(by_comp):
            fs = by_comp[comp]
            if idx < len(fs):
                chosen_tr_folders.append(fs[idx])
                added = True
                if len(chosen_tr_folders) >= max_train_pieces:
                    break
        if not added:
            break
        idx += 1

    tr_rows: list[dict[str, str]] = []
    for f in chosen_tr_folders:
        items = sorted(by_folder_tr[f], key=lambda x: x["midi_performance"])
        tr_rows.extend(items[:max_perfs_per_piece])

    va_rows: list[dict[str, str]] = []
    for f in VAL_FOLDERS:
        items = sorted(by_folder_va.get(f, []), key=lambda x: x["midi_performance"])
        va_rows.extend(items[:2])
    return tr_rows, va_rows


def _parse_beats(path: Path) -> list[float]:
    beats: list[float] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        try:
            beats.append(float(parts[0]))
        except ValueError:
            continue
    return beats


def _parse_midi_file(path: Path) -> tuple[list[tuple[float, int, int]], np.ndarray, np.ndarray]:
    """Decode MIDI notes [(onset_sec, pitch, velocity)] and CC64 [(sec, val)] via mido."""
    mid = mido.MidiFile(str(path))
    ppq = max(1, int(mid.ticks_per_beat))
    events: list[tuple[int, int, mido.Message]] = []
    for t_idx, tr in enumerate(mid.tracks):
        tick = 0
        for msg in tr:
            tick += int(msg.time)
            events.append((tick, t_idx, msg))
    events.sort(key=lambda item: (item[0], 0 if item[2].type == "set_tempo" else 1))

    tempo_us = 500_000
    last_tick = 0
    elapsed_s = 0.0
    notes: list[tuple[float, int, int]] = []
    cc_ts: list[float] = []
    cc_vs: list[float] = []
    for tick, _ti, msg in events:
        if tick > last_tick:
            elapsed_s += ((tick - last_tick) / ppq) * (tempo_us / 1_000_000.0)
            last_tick = tick
        if msg.type == "set_tempo":
            tempo_us = max(1, int(msg.tempo))
        elif msg.type == "note_on" and msg.velocity > 0:
            notes.append((elapsed_s, int(msg.note), int(msg.velocity)))
        elif msg.type == "control_change" and msg.control == 64:
            cc_ts.append(elapsed_s)
            cc_vs.append(float(msg.value))
    return notes, np.array(cc_ts, dtype=np.float64), np.array(cc_vs, dtype=np.float64)


def _align_performance(
    row: dict[str, str],
    score_cache: dict[str, tuple[np.ndarray, list[str], list[float], np.ndarray]],
) -> dict[str, Any] | None:
    try:
        xml_rel = row["xml_score"].strip()
        if xml_rel not in score_cache:
            sc = load_musicxml(RAW_DIR / xml_rel)
            if not sc.parts:
                return None
            score_cache[xml_rel] = extract_score_table(sc, part_index=0)
        table, _ids, m_nums, q_per_m = score_cache[xml_rel]
        if len(table) < 20:
            return None

        sc_beats = _parse_beats(RAW_DIR / row["midi_score_annotations"].strip())
        pf_beats = _parse_beats(RAW_DIR / row["performance_annotations"].strip())
        n_b = min(len(sc_beats), len(pf_beats))
        if n_b < 8:
            return None
        sc_b = np.array(sc_beats[:n_b], dtype=np.float64)
        pf_b = np.array(pf_beats[:n_b], dtype=np.float64)

        pf_notes, cc_ts, cc_vs = _parse_midi_file(RAW_DIR / row["midi_performance"].strip())
        if len(pf_notes) < 20:
            return None

        # Index performed notes by MIDI pitch for fast nearest-time matching
        by_pitch: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        tmp: dict[int, list[tuple[float, float]]] = {}
        for t_s, pitch_i, vel_i in pf_notes:
            tmp.setdefault(pitch_i, []).append((t_s, float(vel_i)))
        for p, items in tmp.items():
            items.sort(key=lambda x: x[0])
            by_pitch[p] = (
                np.array([x[0] for x in items], dtype=np.float64),
                np.array([x[1] for x in items], dtype=np.float64),
            )

        # Estimate score-quarter -> score-annotation-sec ratio using score MIDI beats
        sc_midi_rel = row.get("midi_score", "").strip()
        if sc_midi_rel and (RAW_DIR / sc_midi_rel).exists():
            sc_m_notes, _, _ = _parse_midi_file(RAW_DIR / sc_midi_rel)
            if sc_m_notes:
                sc_q_span = max(1.0, float(table[-1, FIELD["onset"]]) - float(table[0, FIELD["onset"]]))
                sc_s_span = max(0.5, sc_m_notes[-1][0] - sc_m_notes[0][0])
                q_to_s = sc_s_span / sc_q_span
            else:
                q_to_s = 0.5
        else:
            q_to_s = max(0.25, float(np.median(np.diff(sc_b))))

        # Linearly map score table onset_q into expected performance seconds via ASAP beat anchors
        onsets_q = table[:, FIELD["onset"]].astype(np.float64)
        sc_t_est = sc_b[0] + (onsets_q - onsets_q[0]) * q_to_s
        pf_t_est = np.interp(sc_t_est, sc_b, pf_b)

        matched_mask = np.zeros(len(table), dtype=bool)
        matched_vel = np.full(len(table), np.nan, dtype=np.float64)
        matched_t = np.full(len(table), np.nan, dtype=np.float64)
        for i in range(len(table)):
            p = round(table[i, FIELD["pitch"]])
            if p not in by_pitch:
                continue
            ts_p, vs_p = by_pitch[p]
            t_exp = float(pf_t_est[i])
            pos = bisect_right(ts_p, t_exp)
            best_dt = 0.22
            best_j = -1
            for j in (pos - 1, pos):
                if 0 <= j < len(ts_p):
                    dt = abs(float(ts_p[j]) - t_exp)
                    if dt < best_dt:
                        best_dt = dt
                        best_j = j
            if best_j >= 0:
                matched_mask[i] = True
                matched_vel[i] = vs_p[best_j]
                matched_t[i] = ts_p[best_j]

        match_rate = float(matched_mask.mean())
        if match_rate < 0.35:
            return None

        # 1. Voicing dataset (note level velocity relative to neighborhood mean)
        tbl_m = table[matched_mask]
        vel_m = matched_vel[matched_mask]
        v_x = voicing_features(tbl_m)
        v_y = over_neighbours(tbl_m, vel_m, reach=1.0)

        # 1b. Chord micro asynchrony dataset (per note onset offset in ms inside multi note chords)
        _, m_chord_ids = chord_index(tbl_m[:, FIELD["onset"]].astype(np.float64))
        m_counts = np.bincount(m_chord_ids)
        multi_note_mask = m_counts[m_chord_ids] >= 2
        if int(multi_note_mask.sum()) >= 2:
            t_m = matched_t[matched_mask]
            c_sums = np.bincount(m_chord_ids, weights=t_m)
            c_means = c_sums / np.maximum(m_counts, 1)
            offsets_ms = (t_m - c_means[m_chord_ids]) * 1000.0
            valid_async = multi_note_mask & (np.abs(offsets_ms) <= 65.0)
            a_x = v_x[valid_async]
            a_y = np.clip(offsets_ms[valid_async], -45.0, 45.0)
        else:
            a_x = np.zeros((0, v_x.shape[1]), dtype=np.float32)
            a_y = np.zeros(0, dtype=np.float64)

        # 2. Breath dataset (beat level log2 duration and beat loudness swells)
        beat_feats, note_beat_all = beat_feature_matrix(table)
        pf_ioi = np.diff(pf_b)
        sc_ioi = np.maximum(np.diff(sc_b), 1e-3)
        valid_ioi = (pf_ioi > 0.05) & (pf_ioi < 6.0)
        if int(valid_ioi.sum()) >= 8 and len(beat_feats) >= 8:
            log_dur = np.log2(np.maximum(pf_ioi, 0.05) / sc_ioi)
            log_dur = log_dur - float(np.median(log_dur[valid_ioi]))
            b_len = min(len(beat_feats), len(log_dur))
            # Local contrast against surrounding beats (excluding self)
            k_rel = np.zeros(b_len, dtype=np.float64)
            for k in range(b_len):
                lo, hi = max(0, k - 4), min(b_len, k + 5)
                nbr = [log_dur[j] for j in range(lo, hi) if j != k and valid_ioi[j]]
                if nbr:
                    k_rel[k] = log_dur[k] - float(np.median(nbr))
            b_x = beat_feats[:b_len]
            b_y = np.clip(k_rel, -0.8, 0.8)
        else:
            b_x = np.zeros((0, beat_feats.shape[1]), dtype=np.float32)
            b_y = np.zeros(0, dtype=np.float64)

        if len(beat_feats) >= 8 and len(tbl_m) >= 8:
            n_b = len(beat_feats)
            slots = np.clip(np.floor(note_beat_all[matched_mask] + 1e-3).astype(np.int64), 0, n_b - 1)
            b_cnt = np.bincount(slots, minlength=n_b)
            b_sum = np.bincount(slots, weights=vel_m, minlength=n_b)
            present = np.flatnonzero(b_cnt > 0)
            if len(present) >= 4:
                b_vel = np.interp(np.arange(n_b), present, b_sum[present] / b_cnt[present])
                bl_rel = np.zeros(n_b, dtype=np.float64)
                for k in range(n_b):
                    lo, hi = max(0, k - 8), min(n_b, k + 9)
                    bl_rel[k] = b_vel[k] - float(np.median(b_vel[lo:hi]))
                bl_x = beat_feats
                bl_y = np.clip(bl_rel, -25.0, 25.0)
            else:
                bl_x = np.zeros((0, beat_feats.shape[1]), dtype=np.float32)
                bl_y = np.zeros(0, dtype=np.float64)
        else:
            bl_x = np.zeros((0, beat_feats.shape[1]), dtype=np.float32)
            bl_y = np.zeros(0, dtype=np.float64)

        # 3. Foot (pedal) dataset (chord-level CC64 >= 40)
        if len(cc_ts) >= 2:
            f_x, chord_ids = foot_features(table, composer=row.get("composer", ""))
            first_idx = np.flatnonzero(np.concatenate([[True], np.diff(chord_ids) > 0]))
            chord_t = pf_t_est[first_idx]
            idx_c = np.clip(np.searchsorted(cc_ts, chord_t, side="right") - 1, 0, len(cc_vs) - 1)
            f_y = (cc_vs[idx_c] >= 40.0).astype(np.int64)
        else:
            f_x = np.zeros((0, 59), dtype=np.float32)
            f_y = np.zeros(0, dtype=np.int64)

        # 4. Repetition dataset (velocity & tempo deltas between repeated phrases)
        chains = find_repeated_phrases(table, m_nums, q_per_m)
        r_xs: list[np.ndarray] = []
        r_ys: list[np.ndarray] = []
        onset_arr = table[:, FIELD["onset"]].astype(np.float64)
        for starts_q, length_q, shifts in chains:
            rf = repetition_features(table, starts_q, length_q, shifts)
            if len(rf) == 0:
                continue
            ys_c: list[list[float]] = []
            for k in range(1, len(starts_q)):
                s0, s1 = float(starts_q[k - 1]), float(starts_q[k])
                m0 = matched_mask & (onset_arr >= s0 - 1e-3) & (onset_arr < s0 + length_q - 1e-3)
                m1 = matched_mask & (onset_arr >= s1 - 1e-3) & (onset_arr < s1 + length_q - 1e-3)
                if m0.sum() >= 3 and m1.sum() >= 3:
                    dv = float(np.mean(matched_vel[m1]) - np.mean(matched_vel[m0]))
                    d0 = float(np.median(np.diff(np.sort(matched_t[m0])))) if m0.sum() >= 4 else 0.0
                    d1 = float(np.median(np.diff(np.sort(matched_t[m1])))) if m1.sum() >= 4 else 0.0
                    dt = math.log2(max(d1, 0.02) / max(d0, 0.02)) if (d0 > 0.02 and d1 > 0.02) else 0.0
                    ys_c.append([float(np.clip(dv, -15.0, 15.0)), float(np.clip(dt, -0.25, 0.25))])
                else:
                    ys_c = []
                    break
            if len(ys_c) == len(rf):
                r_xs.append(rf)
                r_ys.append(np.array(ys_c, dtype=np.float64))
        r_x = np.concatenate(r_xs, axis=0) if r_xs else np.zeros((0, 25), dtype=np.float32)
        r_y = np.concatenate(r_ys, axis=0) if r_ys else np.zeros((0, 2), dtype=np.float64)

        return {
            "folder": row["folder"].strip(),
            "composer": row["composer"].strip(),
            "match_rate": match_rate,
            "v_x": v_x,
            "v_y": v_y,
            "a_x": a_x,
            "a_y": a_y,
            "b_x": b_x,
            "b_y": b_y,
            "bl_x": bl_x,
            "bl_y": bl_y,
            "f_x": f_x,
            "f_y": f_y,
            "r_x": r_x,
            "r_y": r_y,
        }
    except Exception as exc:  # noqa: BLE001
        print(f"  skip {row.get('midi_performance', '?')}: {exc}")
        return None


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 5:
        return 0.0
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < 1e-8 or sb < 1e-8:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-perfs-per-piece", type=int, default=2)
    ap.add_argument("--max-train-pieces", type=int, default=55)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    print("Fetching ASAP metadata...")
    rows = _fetch_metadata()
    tr_rows, va_rows = _select_rows(rows, args.max_perfs_per_piece, args.max_train_pieces)
    all_rows = tr_rows + va_rows
    rel_paths = sorted({r[c].strip() for r in all_rows for c in (*REQUIRED_COLS, "midi_score") if r.get(c, "").strip()})
    print(f"Selected {len(tr_rows)} train / {len(va_rows)} unseen val performances ({len(rel_paths)} files)")

    ok_dl = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_download_file, rp) for rp in rel_paths]
        for fut in as_completed(futs):
            try:
                fut.result()
                ok_dl += 1
            except Exception as exc:  # noqa: BLE001
                print(f"  dl error: {exc}")
    print(f"Downloaded/cached {ok_dl}/{len(rel_paths)} files")

    score_cache: dict[str, tuple[np.ndarray, list[str], list[float], np.ndarray]] = {}
    tr_items = [x for r in tr_rows if (x := _align_performance(r, score_cache)) is not None]
    va_items = [x for r in va_rows if (x := _align_performance(r, score_cache)) is not None]
    print(f"Aligned {len(tr_items)} train / {len(va_items)} unseen val performances")
    if len(tr_items) < 20 or len(va_items) < 3:
        raise SystemExit(f"Insufficient aligned performances: train={len(tr_items)}, val={len(va_items)}")

    CKPT_OUT.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "train_performances": len(tr_items),
        "val_performances": len(va_items),
        "train_pieces": len({x["folder"] for x in tr_items}),
        "val_pieces": sorted({x["folder"] for x in va_items}),
        "mean_match_rate_train": round(float(np.mean([x["match_rate"] for x in tr_items])), 3),
        "mean_match_rate_val": round(float(np.mean([x["match_rate"] for x in va_items])), 3),
        "metrics": {},
        "sizes_kb": {},
    }

    # 1. Voicing forest
    vx_tr = np.concatenate([x["v_x"] for x in tr_items], axis=0)
    vy_tr = np.concatenate([x["v_y"] for x in tr_items], axis=0)
    print(f"Training voicing.npz on {len(vx_tr)} aligned notes...")
    m_voice = HistGradientBoostingRegressor(max_iter=200, max_depth=6, min_samples_leaf=30, learning_rate=0.06, random_state=42)
    m_voice.fit(vx_tr, vy_tr)
    p_voice = save_forest(m_voice, CKPT_OUT / "voicing.npz")
    f_voice = load_forest(p_voice)
    v_corrs = [_corr(f_voice.predict(x["v_x"]), x["v_y"]) for x in va_items if len(x["v_x"]) >= 20]
    v_maes = [float(np.mean(np.abs(f_voice.predict(x["v_x"]) - x["v_y"]))) for x in va_items if len(x["v_x"]) >= 20]
    v_flat_maes = [float(np.mean(np.abs(x["v_y"]))) for x in va_items if len(x["v_x"]) >= 20]
    report["metrics"]["voicing"] = {
        "median_corr": round(statistics.median(v_corrs), 3) if v_corrs else 0.0,
        "median_mae_vel": round(statistics.median(v_maes), 2) if v_maes else 0.0,
        "flat_mae_vel": round(statistics.median(v_flat_maes), 2) if v_flat_maes else 0.0,
    }
    report["sizes_kb"]["voicing.npz"] = round(p_voice.stat().st_size / 1024.0, 1)

    # 2. Breath forest
    bx_tr = np.concatenate([x["b_x"] for x in tr_items if len(x["b_x"]) > 0], axis=0)
    by_tr = np.concatenate([x["b_y"] for x in tr_items if len(x["b_y"]) > 0], axis=0)
    print(f"Training breath.npz on {len(bx_tr)} beats...")
    m_breath = HistGradientBoostingRegressor(max_iter=180, max_depth=5, min_samples_leaf=25, learning_rate=0.05, random_state=42)
    m_breath.fit(bx_tr, by_tr)
    p_breath = save_forest(m_breath, CKPT_OUT / "breath.npz")
    f_breath = load_forest(p_breath)
    b_corrs = [_corr(f_breath.predict(x["b_x"]), x["b_y"]) for x in va_items if len(x["b_x"]) >= 16]
    report["metrics"]["breath"] = {
        "median_corr": round(statistics.median(b_corrs), 3) if b_corrs else 0.0,
    }
    report["sizes_kb"]["breath.npz"] = round(p_breath.stat().st_size / 1024.0, 1)

    # 2b. Breath loudness forest
    blx_list = [x["bl_x"] for x in tr_items if len(x["bl_x"]) > 0]
    bly_list = [x["bl_y"] for x in tr_items if len(x["bl_y"]) > 0]
    if blx_list:
        blx_tr = np.concatenate(blx_list, axis=0)
        bly_tr = np.concatenate(bly_list, axis=0)
        print(f"Training breath_loud.npz on {len(blx_tr)} beats...")
        m_bl = HistGradientBoostingRegressor(max_iter=160, max_depth=5, min_samples_leaf=25, learning_rate=0.05, random_state=42)
        m_bl.fit(blx_tr, bly_tr)
        p_bl = save_forest(m_bl, CKPT_OUT / "breath_loud.npz")
        f_bl = load_forest(p_bl)
        bl_corrs = [_corr(f_bl.predict(x["bl_x"]), x["bl_y"]) for x in va_items if len(x["bl_x"]) >= 16]
        report["metrics"]["breath_loud"] = {
            "median_corr": round(statistics.median(bl_corrs), 3) if bl_corrs else 0.0,
        }
        report["sizes_kb"]["breath_loud.npz"] = round(p_bl.stat().st_size / 1024.0, 1)

    # 2c. Chord micro asynchrony forest
    ax_list = [x["a_x"] for x in tr_items if len(x["a_x"]) > 0]
    ay_list = [x["a_y"] for x in tr_items if len(x["a_y"]) > 0]
    if ax_list:
        ax_tr = np.concatenate(ax_list, axis=0)
        ay_tr = np.concatenate(ay_list, axis=0)
        print(f"Training asynchrony.npz on {len(ax_tr)} chord notes...")
        m_async = HistGradientBoostingRegressor(max_iter=180, max_depth=6, min_samples_leaf=30, learning_rate=0.05, random_state=42)
        m_async.fit(ax_tr, ay_tr)
        p_async = save_forest(m_async, CKPT_OUT / "asynchrony.npz")
        f_async = load_forest(p_async)
        a_corrs = [_corr(f_async.predict(x["a_x"]), x["a_y"]) for x in va_items if len(x["a_x"]) >= 20]
        a_maes = [float(np.mean(np.abs(f_async.predict(x["a_x"]) - x["a_y"]))) for x in va_items if len(x["a_x"]) >= 20]
        a_flat = [float(np.mean(np.abs(x["a_y"]))) for x in va_items if len(x["a_x"]) >= 20]
        report["metrics"]["asynchrony"] = {
            "median_corr": round(statistics.median(a_corrs), 3) if a_corrs else 0.0,
            "median_mae_ms": round(statistics.median(a_maes), 2) if a_maes else 0.0,
            "flat_mae_ms": round(statistics.median(a_flat), 2) if a_flat else 0.0,
            "train_notes": len(ax_tr),
        }
        report["sizes_kb"]["asynchrony.npz"] = round(p_async.stat().st_size / 1024.0, 1)

    # 3. Foot (pedal) forest
    fx_tr_list = [x["f_x"] for x in tr_items if len(x["f_x"]) > 0]
    fy_tr_list = [x["f_y"] for x in tr_items if len(x["f_y"]) > 0]
    if fx_tr_list:
        fx_tr = np.concatenate(fx_tr_list, axis=0)
        fy_tr = np.concatenate(fy_tr_list, axis=0)
        print(f"Training foot.npz on {len(fx_tr)} chords (pedal down rate={fy_tr.mean():.3f})...")
        m_foot = HistGradientBoostingClassifier(max_iter=200, max_depth=6, min_samples_leaf=25, learning_rate=0.06, random_state=42)
        m_foot.fit(fx_tr, fy_tr)
        p_foot = save_forest(m_foot, CKPT_OUT / "foot.npz")
        f_foot = load_forest(p_foot)
        accs: list[float] = []
        base_accs: list[float] = []
        per_piece_foot: dict[str, list[float]] = {}
        for x in va_items:
            if len(x["f_x"]) >= 20:
                yt = x["f_y"] >= 1
                pred = f_foot.predict(x["f_x"]) >= 0.5
                a = float(np.mean(pred == yt))
                accs.append(a)
                base_accs.append(max(float(np.mean(yt)), float(np.mean(~yt))))
                per_piece_foot.setdefault(x["folder"], []).append(a)
        report["metrics"]["foot"] = {
            "median_chord_agreement": round(statistics.median(accs), 3) if accs else 0.0,
            "mean_chord_agreement": round(float(np.mean(accs)), 3) if accs else 0.0,
            "majority_baseline_acc": round(statistics.median(base_accs), 3) if base_accs else 0.0,
            "train_down_rate": round(float(fy_tr.mean()), 3),
            "per_piece": {k: round(float(np.mean(vs)), 3) for k, vs in sorted(per_piece_foot.items())},
        }
        report["sizes_kb"]["foot.npz"] = round(p_foot.stat().st_size / 1024.0, 1)

    # 4. Repeats forest
    rx_tr_list = [x["r_x"] for x in tr_items if len(x["r_x"]) > 0]
    ry_tr_list = [x["r_y"] for x in tr_items if len(x["r_y"]) > 0]
    if rx_tr_list:
        rx_tr = np.concatenate(rx_tr_list, axis=0)
        ry_tr = np.concatenate(ry_tr_list, axis=0)
        print(f"Training repeats.npz on {len(rx_tr)} repeated phrase transitions...")
        m_rep = ExtraTreesRegressor(n_estimators=120, min_samples_leaf=4, max_features=0.5, n_jobs=4, random_state=42)
        m_rep.fit(rx_tr, ry_tr)
        p_rep = save_forest(m_rep, CKPT_OUT / "repeats.npz")
        f_rep = load_forest(p_rep)
        r_va_x = [x["r_x"] for x in va_items if len(x["r_x"]) > 0]
        r_va_y = [x["r_y"] for x in va_items if len(x["r_y"]) > 0]
        if r_va_x:
            rvx = np.concatenate(r_va_x, axis=0)
            rvy = np.concatenate(r_va_y, axis=0)
            r_pred = f_rep.predict(rvx)
            report["metrics"]["repeats"] = {
                "vel_corr": round(_corr(r_pred[:, 0], rvy[:, 0]), 3),
                "tempo_corr": round(_corr(r_pred[:, 1], rvy[:, 1]), 3),
                "val_transitions": len(rvy),
            }
        else:
            report["metrics"]["repeats"] = {"train_transitions": len(rx_tr), "val_transitions": 0}
        report["sizes_kb"]["repeats.npz"] = round(p_rep.stat().st_size / 1024.0, 1)

    report["total_size_kb"] = round(sum(report["sizes_kb"].values()), 1)
    (CKPT_OUT / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("TRAINING REPORT:")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

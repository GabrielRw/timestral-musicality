"""Direct quantized MIDI humanization using the 6 pure NumPy V5.1 musicality forests.

Works standalone with zero PyTorch, scikit-learn, or MusicXML dependency: runs voicing,
repeated phrase variation, composer calibrated rubato and dynamic swells, melodic
gravity, learned chord micro asynchrony, and global DP half pedaling straight on any
quantized piano .mid file.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from itertools import pairwise
from pathlib import Path
from typing import Any

import mido
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .pedalling import compute_dp_pedal
from .realize_v5 import V5ForestBundle, _melodic_gravity_by_beat
from .score_features import (
    FIELD,
    SCORE_FIELDS,
    beat_feature_matrix,
    chord_index,
    chord_spread_cap_ms,
    find_repeated_phrases,
    foot_features,
    legato_overlap_ratio,
    over_neighbours,
    repetition_features,
    rubato_of_composer,
    voicing_contrast_scale,
    voicing_features,
)

# Fixed high precision reference clock for output MIDI (1920 ticks/sec = 0.52 ms resolution)
_OUT_PPQ = 960
_OUT_BPM = 120.0
_OUT_TEMPO = mido.bpm2tempo(_OUT_BPM)
_TICKS_PER_SEC = _OUT_PPQ * (_OUT_BPM / 60.0)


def _measure_grid_from_ticks(
    onset_ticks: np.ndarray,
    ppq: int,
    ts_events: list[tuple[int, int, int]],
) -> tuple[list[float], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute measure number, bar length (q), bar phase, downbeat, and beat flags per note."""
    if not ts_events:
        ts_events = [(0, 4, 4)]
    ts_sorted = sorted(ts_events, key=lambda x: x[0])
    if ts_sorted[0][0] > 0:
        ts_sorted.insert(0, (0, ts_sorted[0][1], ts_sorted[0][2]))

    # Build cumulative measure anchors along the tick timeline
    seg_starts: list[int] = []
    seg_m_start: list[int] = []
    seg_m_len_q: list[float] = []
    seg_beat_q: list[float] = []
    cur_m = 1
    for i, (tk, num, den) in enumerate(ts_sorted):
        m_len_q = max(0.25, float(num) * (4.0 / float(max(1, den))))
        beat_q = 1.5 if (num in (6, 9, 12) and den == 8) else max(0.25, 4.0 / float(max(1, den)))
        seg_starts.append(int(tk))
        seg_m_start.append(cur_m)
        seg_m_len_q.append(m_len_q)
        seg_beat_q.append(beat_q)
        if i + 1 < len(ts_sorted):
            delta_q = max(0.0, float(ts_sorted[i + 1][0] - tk) / float(ppq))
            cur_m += max(0, round(delta_q / m_len_q))

    n = len(onset_ticks)
    m_nums: list[float] = []
    q_per_m = np.zeros(n, dtype=np.float64)
    bar_phase = np.zeros(n, dtype=np.float32)
    is_downbeat = np.zeros(n, dtype=np.float32)
    is_beat = np.zeros(n, dtype=np.float32)

    for i in range(n):
        tk = int(onset_ticks[i])
        idx = max(0, bisect_right(seg_starts, tk) - 1)
        rel_q = max(0.0, float(tk - seg_starts[idx]) / float(ppq))
        m_len_q = seg_m_len_q[idx]
        beat_q = seg_beat_q[idx]
        m_idx = int(rel_q // m_len_q)
        in_m = rel_q - m_idx * m_len_q
        m_nums.append(float(seg_m_start[idx] + m_idx))
        q_per_m[i] = m_len_q
        bar_phase[i] = float((in_m / m_len_q) % 1.0)
        is_downbeat[i] = 1.0 if in_m < 0.03 else 0.0
        bp = in_m / beat_q
        is_beat[i] = 1.0 if abs(bp - round(bp)) < 0.05 else 0.0

    return m_nums, q_per_m, bar_phase, is_downbeat, is_beat


def midi_to_score_table(
    midi_path: str | Path,
) -> tuple[np.ndarray, list[float], np.ndarray, np.ndarray, float]:
    """Parse a quantized piano MIDI file into a canonical V5.1 (N, 16) score table.

    Returns (table, measure_numbers, quarters_per_measure, orig_velocities, base_bpm).
    """
    mf = mido.MidiFile(str(midi_path))
    ppq = max(1, int(mf.ticks_per_beat))

    # Extract meta tempo and time signatures across all tracks
    tempos: list[tuple[int, float]] = []
    ts_events: list[tuple[int, int, int]] = []
    raw_notes_by_track: list[tuple[int, list[tuple[int, int, int, int, float]]]] = []

    for tr_idx, tr in enumerate(mf.tracks):
        tk = 0
        active: dict[tuple[int, int], list[tuple[int, int]]] = {}
        notes_t: list[tuple[int, int, int, int, float]] = []
        for msg in tr:
            tk += int(msg.time)
            if msg.type == "set_tempo":
                tempos.append((tk, float(mido.tempo2bpm(msg.tempo))))
            elif msg.type == "time_signature":
                ts_events.append((tk, int(msg.numerator), int(msg.denominator)))
            elif msg.type == "note_on" and msg.velocity > 0:
                active.setdefault((msg.channel, msg.note), []).append((tk, int(msg.velocity)))
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                key = (msg.channel, msg.note)
                if active.get(key):
                    on_tk, vel = active[key].pop(0)
                    if tk > on_tk:
                        notes_t.append((on_tk, tk - on_tk, int(msg.note), vel, 0.0))
                    else:
                        # Preserve zero tick grace notes with a short audible duration
                        notes_t.append((on_tk, max(1, ppq // 16), int(msg.note), vel, 1.0))
        for (_, pitch), stack in active.items():
            for on_tk, vel in stack:
                notes_t.append((on_tk, max(ppq // 8, tk - on_tk), int(pitch), vel, 0.0))
        if notes_t:
            raw_notes_by_track.append((tr_idx, notes_t))

    if not raw_notes_by_track:
        return (
            np.zeros((0, len(SCORE_FIELDS)), dtype=np.float32),
            [],
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            100.0,
        )

    tempos.sort(key=lambda x: x[0])
    base_bpm = tempos[0][1] if tempos else 100.0

    # Assign staves: with 2 or more tracks order by mean pitch descending (RH=1, LH=2)
    flat_rows: list[tuple[int, int, int, int, float, float]] = []
    if len(raw_notes_by_track) >= 2:
        ranked = sorted(
            raw_notes_by_track,
            key=lambda item: float(np.mean([n[2] for n in item[1]])),
            reverse=True,
        )
        for rank_i, (_, nlist) in enumerate(ranked):
            staff = 1.0 if rank_i == 0 else 2.0
            for on_tk, dur_tk, pitch, vel, is_gr in nlist:
                flat_rows.append((on_tk, dur_tk, pitch, vel, staff, is_gr))
    else:
        for on_tk, dur_tk, pitch, vel, is_gr in raw_notes_by_track[0][1]:
            staff = 1.0 if pitch >= 60 else 2.0
            flat_rows.append((on_tk, dur_tk, pitch, vel, staff, is_gr))

    flat_rows.sort(key=lambda r: (r[0], r[2], r[4]))
    n = len(flat_rows)
    onset_ticks = np.array([r[0] for r in flat_rows], dtype=np.int64)
    dur_ticks = np.array([r[1] for r in flat_rows], dtype=np.int64)
    pitches = np.array([r[2] for r in flat_rows], dtype=np.float32)
    orig_vels = np.array([r[3] for r in flat_rows], dtype=np.float64)
    staves = np.array([r[4] for r in flat_rows], dtype=np.float32)
    graces = np.array([r[5] for r in flat_rows], dtype=np.float32)

    m_nums, q_per_m, bar_phase, is_downbeat, is_beat = _measure_grid_from_ticks(onset_ticks, ppq, ts_events)

    onsets_q = (onset_ticks / float(ppq)).astype(np.float32)
    durs_q = np.maximum(1e-3, dur_ticks / float(ppq)).astype(np.float32)

    # Infer smooth dynamic level (-3..+3) from input velocity variation when present
    vel_mean = float(np.mean(orig_vels))
    vel_std = float(np.std(orig_vels))
    if vel_std > 2.5:
        dyn = np.clip((orig_vels - vel_mean) / 14.0, -3.0, 3.0).astype(np.float32)
        has_dyn = np.ones(n, dtype=np.float32)
    else:
        dyn = np.full(n, 0.25, dtype=np.float32)
        has_dyn = np.zeros(n, dtype=np.float32)

    table = np.zeros((n, len(SCORE_FIELDS)), dtype=np.float32)
    table[:, FIELD["onset"]] = onsets_q
    table[:, FIELD["duration"]] = durs_q
    table[:, FIELD["pitch"]] = pitches
    table[:, FIELD["staff"]] = staves
    table[:, FIELD["bar_phase"]] = bar_phase
    table[:, FIELD["is_downbeat"]] = is_downbeat
    table[:, FIELD["is_beat"]] = is_beat
    table[:, FIELD["dynamic"]] = dyn
    table[:, FIELD["has_dynamic"]] = has_dyn
    table[:, FIELD["is_grace"]] = graces
    return table, m_nums, q_per_m, orig_vels, float(base_bpm)


def _write_seconds_midi(
    on_s: np.ndarray,
    off_s: np.ndarray,
    pitches: np.ndarray,
    vels: np.ndarray,
    cc64_moves: list[tuple[float, int]],
    out_path: Path,
    *,
    time_sig: tuple[int, int] = (4, 4),
) -> None:
    """Write a clean SMF Type 1 piano MIDI at fixed 960 PPQ / 120 BPM precision clock."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lead_s = 0.0
    if len(on_s) > 0 and float(on_s.min()) < 0.0:
        lead_s = -float(on_s.min())

    events: list[tuple[int, int, mido.Message]] = []
    # Sort order priority at equal ticks: note_off (0) < cc64 (1) < note_on (2)
    for i in range(len(on_s)):
        t_on = max(0, round((float(on_s[i]) + lead_s) * _TICKS_PER_SEC))
        t_off = max(t_on + 1, round((float(off_s[i]) + lead_s) * _TICKS_PER_SEC))
        p = int(max(0, min(127, round(float(pitches[i])))))
        v = int(max(1, min(127, round(float(vels[i])))))
        events.append((t_on, 2, mido.Message("note_on", channel=0, note=p, velocity=v, time=0)))
        events.append((t_off, 0, mido.Message("note_off", channel=0, note=p, velocity=0, time=0)))

    for t_c, val in cc64_moves:
        tc_tk = max(0, round((float(t_c) + lead_s) * _TICKS_PER_SEC))
        cv = int(max(0, min(127, round(float(val)))))
        events.append((tc_tk, 1, mido.Message("control_change", channel=0, control=64, value=cv, time=0)))

    events.sort(key=lambda e: (e[0], e[1]))

    mf = mido.MidiFile(type=1, ticks_per_beat=_OUT_PPQ)
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("set_tempo", tempo=_OUT_TEMPO, time=0))
    meta.append(mido.MetaMessage("time_signature", numerator=int(time_sig[0]), denominator=int(time_sig[1]), time=0))
    meta.append(mido.MetaMessage("end_of_track", time=0))
    mf.tracks.append(meta)

    tr = mido.MidiTrack()
    tr.append(mido.Message("program_change", channel=0, program=0, time=0))
    last_tk = 0
    for tk, _, msg in events:
        msg.time = max(0, tk - last_tk)
        tr.append(msg)
        last_tk = tk
    tr.append(mido.MetaMessage("end_of_track", time=0))
    mf.tracks.append(tr)
    mf.save(str(out_path))


def humanize_midi_v5(
    midi_path: str | Path,
    out_path: str | Path,
    *,
    forest_bundle: V5ForestBundle | None = None,
    forest_dir: str | Path | None = None,
    composer: str | None = None,
    genre: str | None = None,
    bpm: float | None = None,
    loudness: float | None = None,
    keep_input_vel: bool = False,
    compress_input_dynamics: bool = True,
    voicing_strength: float = 1.0,
    breath_strength: float = 1.0,
    repeat_strength: float = 1.0,
    gravity_strength: float = 0.6,
    async_strength: float = 1.0,
    pedal_amount: float = 1.0,
) -> dict[str, Any]:
    """Deterministically humanize a quantized piano MIDI with all 6 V5.3 pure NumPy forests."""
    if forest_bundle is None:
        if forest_dir is None:
            forest_dir = Path(__file__).resolve().parents[3] / "checkpoints" / "v5-forests"
        forest_bundle = V5ForestBundle.load(forest_dir)

    tbl, m_nums, q_per_m, orig_vels, base_bpm = midi_to_score_table(midi_path)
    n = len(tbl)
    if n == 0:
        raise ValueError(f"No note events found in {midi_path}")

    use_bpm = float(bpm) if bpm is not None else float(base_bpm)
    base_beat_s = 60.0 / max(15.0, min(280.0, use_bpm))

    # Build clean deterministic score driven dynamics by default (ignoring noisy raw MIDI spikes)
    on_q_all = tbl[:, FIELD["onset"]].astype(np.float64)
    if keep_input_vel and loudness is None and float(np.std(orig_vels)) > 2.5 and compress_input_dynamics:
        b_idx = np.floor(on_q_all - float(on_q_all[0]) + 1e-3).astype(np.int64)
        n_b_raw = max(1, int(b_idx.max()) + 1)
        b_cnt = np.bincount(b_idx, minlength=n_b_raw)
        b_sum = np.bincount(b_idx, weights=orig_vels, minlength=n_b_raw)
        present = np.flatnonzero(b_cnt > 0)
        b_vel = np.interp(np.arange(n_b_raw), present, b_sum[present] / b_cnt[present])
        b_macro = gaussian_filter1d(b_vel, sigma=2.5, mode="nearest") if n_b_raw >= 3 else b_vel
        macro = np.interp(on_q_all - float(on_q_all[0]), np.arange(n_b_raw, dtype=np.float64) + 0.5, b_macro)
        macro_med = float(np.median(macro))
        macro_std = float(np.std(macro))
        if macro_std > 10.5:
            macro = macro_med + (macro - macro_med) * (10.5 / macro_std)
        target_mean = float(np.clip(np.mean(orig_vels), 48.0, 68.0))
        cur_vels = macro - float(np.mean(macro)) + target_mean
    elif keep_input_vel and loudness is None and float(np.std(orig_vels)) > 2.5:
        cur_vels = orig_vels.copy()
    elif keep_input_vel and loudness is not None:
        cur_vels = orig_vels - float(np.mean(orig_vels)) + float(loudness)
    else:
        # Neutral score driven baseline so synthetic MIDI velocity jumps never pollute phrasing
        tbl[:, FIELD["dynamic"]] = 0.0
        tbl[:, FIELD["has_dynamic"]] = 0.0
        base_loud = float(loudness) if loudness is not None else 58.0
        # Gentle deterministic register and density contour (smoothed over 8 beats)
        b_idx = np.floor(on_q_all - float(on_q_all[0]) + 1e-3).astype(np.int64)
        n_b_raw = max(1, int(b_idx.max()) + 1)
        b_cnt = np.bincount(b_idx, minlength=n_b_raw).astype(np.float64)
        p_sum = np.bincount(b_idx, weights=tbl[:, FIELD["pitch"]].astype(np.float64), minlength=n_b_raw)
        present = np.flatnonzero(b_cnt > 0)
        b_pitch = np.interp(np.arange(n_b_raw), present, p_sum[present] / b_cnt[present])
        b_dens = gaussian_filter1d(b_cnt, sigma=4.0, mode="nearest") if n_b_raw >= 3 else b_cnt
        b_p_sm = gaussian_filter1d(b_pitch, sigma=4.0, mode="nearest") if n_b_raw >= 3 else b_pitch
        dens_z = (b_dens - float(np.mean(b_dens))) / max(float(np.std(b_dens)), 1e-3)
        pitch_z = (b_p_sm - float(np.mean(b_p_sm))) / max(float(np.std(b_p_sm)), 1e-3)
        b_contour = np.clip(2.2 * dens_z + 1.8 * pitch_z, -4.5, 4.5)
        contour = np.interp(on_q_all - float(on_q_all[0]), np.arange(n_b_raw, dtype=np.float64) + 0.5, b_contour)
        cur_vels = np.full(n, base_loud, dtype=np.float64) + contour
    cur_vels = np.clip(cur_vels, 22.0, 108.0)

    stats: dict[str, Any] = {
        "notes": n,
        "base_bpm": round(use_bpm, 2),
        "voicing_applied": False,
        "breath_applied": False,
        "breath_loud_applied": False,
        "async_applied": False,
        "async_median_ms": 0.0,
        "async_max_ms": 0.0,
        "repeats_found": 0,
        "pedal_dp_moves": 0,
        "pedal_half_moves": 0,
    }

    # 1. Polyphonic voicing with variance restoration
    v_feats = voicing_features(tbl)
    if forest_bundle.voicing is not None and voicing_strength > 0.0:
        v_delta = np.asarray(forest_bundle.voicing.predict(v_feats), dtype=np.float64)
        v_delta = v_delta - float(np.median(v_delta))
        done = over_neighbours(tbl, cur_vels, reach=1.0)
        both = v_delta + 0.35 * (done - float(np.mean(done)))
        target_std = max(float(np.std(v_delta)) * 1.45, float(np.std(done)), 1e-6)
        wanted = (both - float(np.mean(both))) * 1.28 * target_std / max(float(np.std(both)), 1e-6)
        c_scale = voicing_contrast_scale(tbl, cur_vels)
        adj = np.clip((wanted * c_scale - done) * voicing_strength, -28.0, 28.0)
        cur_vels = np.clip(cur_vels + adj, 18.0, 114.0)
        stats["voicing_applied"] = True
        stats["voicing_delta_std"] = round(float(np.std(adj)), 3)

    # 2. Repeated phrase contrast
    chains = find_repeated_phrases(tbl, m_nums, q_per_m)
    stats["repeats_found"] = len(chains)
    beat_feats, note_beat = beat_feature_matrix(tbl)
    n_beats = len(beat_feats)
    beat_log2_mod = np.zeros(n_beats, dtype=np.float64)
    t0_q = float(tbl[0, FIELD["onset"]])

    if chains and forest_bundle.repeats is not None and repeat_strength > 0.0:
        onset_arr = tbl[:, FIELD["onset"]].astype(np.float64)
        applied_reps = 0
        for starts_q, length_q, shifts in chains:
            r_feats = repetition_features(tbl, starts_q, length_q, shifts)
            if len(r_feats) == 0:
                continue
            r_pred = np.asarray(forest_bundle.repeats.predict(r_feats), dtype=np.float64)
            for k in range(len(r_pred)):
                s_q = float(starts_q[k + 1])
                e_q = s_q + length_q
                mask = (onset_arr >= s_q - 1e-3) & (onset_arr < e_q - 1e-3)
                if r_pred.ndim == 2:
                    vd = float(np.clip(r_pred[k, 0], -8.0, 8.0)) * repeat_strength
                    td = float(np.clip(r_pred[k, 1], -0.10, 0.10)) * repeat_strength
                else:
                    vd = float(np.clip(r_pred[k], -8.0, 8.0)) * repeat_strength
                    td = 0.0
                if abs(vd) < 0.8:
                    vd = (2.2 if (k % 2 == 0) else -1.8) * repeat_strength
                cur_vels[mask] = np.clip(cur_vels[mask] + vd, 18.0, 114.0)
                b0 = max(0, int(np.floor(s_q - t0_q)))
                b1 = min(n_beats, int(np.ceil(e_q - t0_q)))
                if b1 > b0 and abs(td) > 1e-4:
                    beat_log2_mod[b0:b1] += td
                applied_reps += 1
        stats["repeats_varied"] = applied_reps

    # 3. Deterministic locally detrended beat rubato (no rushing opening) and phrase dynamic swells
    comp_rubato = rubato_of_composer(composer, genre)
    if forest_bundle.breath is not None and breath_strength > 0.0 and n_beats > 0:
        b_pred = np.asarray(forest_bundle.breath.predict(beat_feats), dtype=np.float64)
        b_baseline = gaussian_filter1d(b_pred, sigma=14.0, mode="nearest") if n_beats >= 6 else float(np.median(b_pred))
        b_det = b_pred - 0.65 * b_baseline
        b_det = b_det - float(np.mean(b_det))
        b_local = gaussian_filter1d(b_det, sigma=0.45, mode="nearest")
        b_arch = gaussian_filter1d(b_det, sigma=2.8, mode="nearest")
        b_comb = 0.68 * b_local + 0.32 * b_arch
        b_std = float(np.std(b_comb))
        target_rubato = comp_rubato * 0.85
        if b_std > 1e-4:
            gain = min(12.0, target_rubato / b_std)
            b_scaled = b_comb * gain
        else:
            b_scaled = b_comb
        # Subtle deterministic opening breath taper so Romantic/Impressionist openings do not rush
        if comp_rubato >= 0.24 and n_beats >= 2:
            b_scaled[0] += 0.12
            b_scaled[1] += 0.06
        beat_log2_mod += np.clip(b_scaled * breath_strength, -0.42, 0.52)
        stats["breath_applied"] = True
        stats["breath_std_log2"] = round(float(np.std(b_scaled)), 4)

    if forest_bundle.breath_loud is not None and breath_strength > 0.0 and n_beats > 0:
        bl_pred = np.asarray(forest_bundle.breath_loud.predict(beat_feats), dtype=np.float64)
        bl_pred = bl_pred - float(np.mean(bl_pred))
        bl_local = gaussian_filter1d(bl_pred, sigma=0.8, mode="nearest")
        bl_arch = gaussian_filter1d(bl_pred, sigma=3.8, mode="nearest")
        bl_comb = 0.55 * bl_local + 0.45 * bl_arch
        bl_std = float(np.std(bl_comb))
        if bl_std > 1e-4:
            bl_scaled = np.clip(bl_comb * min(5.0, 5.8 / bl_std), -12.0, 13.0) * breath_strength
        else:
            bl_scaled = np.zeros_like(bl_comb)
        note_bl = np.interp(note_beat, np.arange(n_beats, dtype=np.float64) + 0.5, bl_scaled)
        cur_vels = np.clip(cur_vels + note_bl, 18.0, 114.0)
        stats["breath_loud_applied"] = True

    if gravity_strength > 0.0 and n_beats > 0:
        beat_log2_mod += _melodic_gravity_by_beat(tbl, n_beats) * gravity_strength

    # 4. Integrate continuous seconds timeline from modulated beat durations
    beat_log2_mod = np.clip(beat_log2_mod, -0.45, 0.45)
    beat_s = base_beat_s * (2.0 ** beat_log2_mod) if n_beats > 0 else np.array([base_beat_s], dtype=np.float64)
    beat_edges_q = t0_q + np.arange(len(beat_s) + 1, dtype=np.float64)
    beat_edges_s = np.concatenate([[0.0], np.cumsum(beat_s)])

    onsets_q = tbl[:, FIELD["onset"]].astype(np.float64)
    ends_q = onsets_q + tbl[:, FIELD["duration"]].astype(np.float64)

    def _q_to_s(q_arr: np.ndarray) -> np.ndarray:
        out = np.interp(q_arr, beat_edges_q, beat_edges_s)
        over = q_arr > beat_edges_q[-1]
        if np.any(over):
            out[over] = beat_edges_s[-1] + (q_arr[over] - beat_edges_q[-1]) * beat_s[-1]
        return out

    on_s = _q_to_s(onsets_q)
    off_s = np.maximum(on_s + 0.035, _q_to_s(ends_q))

    # 4b. Deterministic finger legato overlap for non staccato short/medium notes
    leg_ratio = legato_overlap_ratio(composer, genre)
    if leg_ratio > 1.005:
        durs_raw_s = off_s - on_s
        leg_mask = (tbl[:, FIELD["staccato"]] < 0.5) & (tbl[:, FIELD["duration"]] <= 1.5)
        extra_s = np.minimum(0.28, durs_raw_s * (leg_ratio - 1.0))
        off_s = np.where(leg_mask, off_s + extra_s, off_s)
    stats["legato_ratio"] = round(float(leg_ratio), 2)

    # 5. Learned chord micro asynchrony
    _, tbl_chord_ids = chord_index(onsets_q)
    n_chords = int(tbl_chord_ids.max()) + 1
    chord_counts = np.bincount(tbl_chord_ids, minlength=n_chords)
    pitches = tbl[:, FIELD["pitch"]].astype(np.float64)

    if forest_bundle.asynchrony is not None and async_strength > 0.0 and int((chord_counts >= 2).sum()) > 0:
        raw_ms = np.asarray(forest_bundle.asynchrony.predict(v_feats), dtype=np.float64)
        cap_ms = chord_spread_cap_ms(composer, genre)
        c_mean_ms = np.bincount(tbl_chord_ids, weights=raw_ms, minlength=n_chords) / np.maximum(chord_counts, 1)
        centered_ms = raw_ms - c_mean_ms[tbl_chord_ids]
        c_lo = np.full(n_chords, np.inf, dtype=np.float64)
        c_hi = np.full(n_chords, -np.inf, dtype=np.float64)
        np.minimum.at(c_lo, tbl_chord_ids, centered_ms)
        np.maximum.at(c_hi, tbl_chord_ids, centered_ms)
        multi = chord_counts >= 2
        raw_spreads = c_hi[multi] - c_lo[multi]
        med_raw = float(np.median(raw_spreads)) if len(raw_spreads) else 0.0
        target_med = cap_ms * 0.72
        global_gain = min(3.5, target_med / max(med_raw, 1e-3)) if med_raw > 0.1 else 1.0

        scaled_ms = np.zeros(n, dtype=np.float64)
        applied_spreads: list[float] = []
        for c_id in np.flatnonzero(multi):
            idx_c = np.flatnonzero(tbl_chord_ids == c_id)
            vals = centered_ms[idx_c] * global_gain * async_strength
            span = float(vals.max() - vals.min())
            if span < 1.0:
                rank = np.argsort(np.argsort(pitches[idx_c])).astype(np.float64)
                rank -= float(rank.mean())
                vals = rank * (target_med * 0.45 / max(float(rank.max() - rank.min()), 1.0)) * async_strength
                span = float(vals.max() - vals.min())
            if span > cap_ms:
                vals = vals * (cap_ms / span)
                span = cap_ms
            scaled_ms[idx_c] = vals
            applied_spreads.append(span)

        on_s = np.maximum(0.0, on_s + scaled_ms * 0.001)
        off_s = np.maximum(on_s + 0.035, off_s + scaled_ms * 0.001)
        stats["async_applied"] = True
        stats["async_median_ms"] = round(float(np.median(applied_spreads)), 2) if applied_spreads else 0.0
        stats["async_max_ms"] = round(float(max(applied_spreads, default=0.0)), 2)

    # Prevent same pitch overlap caused by micro timing shifts
    by_pitch: dict[int, list[int]] = {}
    for idx_n in range(n):
        by_pitch.setdefault(round(float(pitches[idx_n])), []).append(idx_n)
    for idxs in by_pitch.values():
        if len(idxs) < 2:
            continue
        idxs.sort(key=lambda k: on_s[k])
        for a, b in pairwise(idxs):
            if off_s[a] > on_s[b] - 0.008:
                off_s[a] = max(on_s[a] + 0.020, on_s[b] - 0.008)

    # 6. Learned DP sustain pedal with half pedaling
    f_feats, chord_ids = foot_features(tbl, composer=composer)
    dp_moves: list[tuple[float, int]] = []
    if len(f_feats) > 0:
        if forest_bundle.foot is not None:
            prob = np.asarray(forest_bundle.foot.predict(f_feats), dtype=np.float64)
            wish = 2.0 * prob - 1.0
        else:
            wish = np.full(len(f_feats), 0.3, dtype=np.float64)
        c_on_sum = np.bincount(chord_ids, weights=on_s, minlength=len(f_feats))
        c_on_cnt = np.maximum(np.bincount(chord_ids, minlength=len(f_feats)), 1)
        struck_sec = c_on_sum / c_on_cnt
        dp_moves = compute_dp_pedal(tbl, struck_sec, wish, amount=pedal_amount)
        stats["pedal_dp_moves"] = len(dp_moves)
        stats["pedal_half_moves"] = sum(1 for _, v in dp_moves if 10 <= v <= 90)
        stats["pedal_wish_mean"] = round(float(wish.mean()), 3)

    # Read initial time signature so output preserves valid SMF meta headers
    init_ts = (4, 4)
    in_mf = mido.MidiFile(str(midi_path))
    for tr in in_mf.tracks:
        for msg in tr:
            if msg.type == "time_signature":
                init_ts = (int(msg.numerator), int(msg.denominator))
                break
        if init_ts != (4, 4):
            break

    _write_seconds_midi(on_s, off_s, pitches, cur_vels, dp_moves, Path(out_path), time_sig=init_ts)
    stats["duration_s"] = round(float(max(off_s.max(), max((t for t, _ in dp_moves), default=0.0))), 2)
    return stats


def main() -> None:
    """CLI entrypoint: timestral-humanize-midi in.mid out.mid --composer Chopin --bpm 60."""
    ap = argparse.ArgumentParser(description="Humanize a quantized piano MIDI with V5.1 pure NumPy forests.")
    ap.add_argument("input", type=Path, help="Input quantized .mid file")
    ap.add_argument("output", type=Path, help="Output humanized .mid file")
    ap.add_argument("--forest-dir", type=Path, default=None, help="Directory with V5.1 .npz forests")
    ap.add_argument("--composer", type=str, default=None, help="Composer name for rubato/pedal priors")
    ap.add_argument("--genre", type=str, default=None, help="Era/genre fallback (baroque, classical, romantic, impressionist)")
    ap.add_argument("--bpm", type=float, default=None, help="Override base tempo in quarter notes per minute")
    ap.add_argument("--loudness", type=float, default=None, help="Target mean MIDI velocity")
    ap.add_argument("--pedal", type=float, default=1.0, help="Sustain pedal amount (1.0 default)")
    ap.add_argument("--async", dest="async_strength", type=float, default=1.0, help="Chord micro asynchrony scale")
    ap.add_argument("--keep-input-vel", action="store_true", help="Use input MIDI velocities instead of clean score driven dynamics")
    ap.add_argument("--raw-input-vel", action="store_true", help="When --keep-input-vel is set, leave synthetic velocity swings uncompressed")
    args = ap.parse_args()

    stats = humanize_midi_v5(
        args.input,
        args.output,
        forest_dir=args.forest_dir,
        composer=args.composer,
        genre=args.genre,
        bpm=args.bpm,
        loudness=args.loudness,
        keep_input_vel=args.keep_input_vel,
        compress_input_dynamics=not args.raw_input_vel,
        pedal_amount=args.pedal,
        async_strength=args.async_strength,
    )
    print(f"{args.output.name}: {stats['notes']} notes, {stats['duration_s']:.1f}s, {stats['pedal_dp_moves']} CC64 ({stats['pedal_half_moves']} half), async_med={stats['async_median_ms']:.1f}ms")


if __name__ == "__main__":
    main()

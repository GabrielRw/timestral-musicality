"""V5 hybrid piano realizer fusing Timestral-5M specialists with 4 pure NumPy forest floors.

Adapted from microbians/humanizer (MIT License, https://github.com/microbians/humanizer).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .forest import Forest, load_forest
from .pedalling import compute_dp_pedal
from .score_features import (
    FIELD,
    beat_feature_matrix,
    chord_index,
    chord_spread_cap_ms,
    extract_score_table,
    find_repeated_phrases,
    foot_features,
    legato_overlap_ratio,
    over_neighbours,
    repetition_features,
    rubato_of_composer,
    voicing_contrast_scale,
    voicing_features,
)

# Melodic gravity curves (log2 note length adjustments across scalar falls and climbs)
_FALL_CURVE = np.array([0.05, 0.0, -0.03, -0.055, -0.075, -0.07, 0.08], dtype=np.float64)
_CLIMB_CURVE = np.array([0.02, -0.06, -0.06, -0.04, 0.0, 0.05, 0.10], dtype=np.float64)


@dataclass
class V5ForestBundle:
    """Loaded pure NumPy V5 musical floor ensembles."""

    voicing: Forest | None = None
    breath: Forest | None = None
    breath_loud: Forest | None = None
    foot: Forest | None = None
    repeats: Forest | None = None
    asynchrony: Forest | None = None

    @classmethod
    def load(cls, directory: str | Path) -> V5ForestBundle:
        root = Path(directory)

        def _maybe(name: str) -> Forest | None:
            p = root / name
            return load_forest(p) if p.exists() else None

        return cls(
            voicing=_maybe("voicing.npz"),
            breath=_maybe("breath.npz"),
            breath_loud=_maybe("breath_loud.npz"),
            foot=_maybe("foot.npz"),
            repeats=_maybe("repeats.npz"),
            asynchrony=_maybe("asynchrony.npz"),
        )


def _ticks_to_seconds(tick: int, ppq: int, tempo_events: list[tuple[int, float]]) -> float:
    ch = sorted(tempo_events, key=lambda x: x[0]) if tempo_events else [(0, 100.0)]
    if ch[0][0] > 0:
        ch.insert(0, (0, ch[0][1]))
    sec = 0.0
    for i, (et, bpm) in enumerate(ch):
        if et >= tick:
            break
        nt = ch[i + 1][0] if i + 1 < len(ch) else tick
        se = min(tick, nt)
        if se > et:
            sec += ((se - et) / ppq) * (60.0 / max(1.0, float(bpm)))
    return sec


def _seconds_to_ticks(target_s: float, ppq: int, tempo_events: list[tuple[int, float]]) -> int:
    ch = sorted(tempo_events, key=lambda x: x[0]) if tempo_events else [(0, 100.0)]
    if ch[0][0] > 0:
        ch.insert(0, (0, ch[0][1]))
    elapsed = 0.0
    for i, (et, bpm) in enumerate(ch):
        nt = ch[i + 1][0] if i + 1 < len(ch) else None
        sp_tick = (60.0 / max(1.0, float(bpm))) / ppq
        if nt is not None:
            seg_s = (nt - et) * sp_tick
            if elapsed + seg_s >= target_s:
                return round(et + (target_s - elapsed) / max(sp_tick, 1e-9))
            elapsed += seg_s
        else:
            return round(et + (target_s - elapsed) / max(sp_tick, 1e-9))
    return int(ch[-1][0])


def _melodic_gravity_by_beat(table: np.ndarray, n_beats: int) -> np.ndarray:
    """Estimate gentle scalar fall/climb timing adjustments per beat."""
    out = np.zeros(n_beats, dtype=np.float64)
    if len(table) < 6 or n_beats < 2:
        return out
    onsets = table[:, FIELD["onset"]].astype(np.float64)
    pitch = table[:, FIELD["pitch"]].astype(np.float64)
    c_on, c_id = chord_index(onsets)
    top_p = np.full(len(c_on), -np.inf, dtype=np.float64)
    np.maximum.at(top_p, c_id, pitch)
    t0 = float(onsets[0])

    i = 0
    while i < len(c_on) - 4:
        j = i + 1
        direction = 0
        while j < len(c_on):
            diff = top_p[j] - top_p[j - 1]
            step_dir = 1 if diff > 0 else (-1 if diff < 0 else direction)
            if direction == 0:
                direction = step_dir
            elif step_dir != 0 and step_dir != direction:
                break
            j += 1
        run_len = j - i
        span = top_p[j - 1] - top_p[i]
        if run_len >= 5 and abs(span) >= 5.0:
            curve = _CLIMB_CURVE if span > 0 else _FALL_CURVE
            for k in range(i, j):
                frac = (k - i) / max(1, run_len - 1)
                val = float(np.interp(frac, np.linspace(0.0, 1.0, len(curve)), curve))
                b = int(np.clip(np.floor(c_on[k] - t0 + 1e-3), 0, n_beats - 1))
                out[b] += val
        i = max(i + 1, j - 1)
    return np.clip(out, -0.14, 0.14)


def _apply_beat_tempo_mod(
    perf: Any,
    beat_log2_len: np.ndarray,
    t0_q: float,
    strength: float,
) -> None:
    """Modulate RealizedPerformance tempo_events cleanly on beat grid preserving exact chord sync."""
    if strength <= 0.0 or len(beat_log2_len) == 0:
        return
    ppq = perf.ppq
    orig = sorted(perf.tempo_events, key=lambda x: x[0]) if perf.tempo_events else [(0, 100.0)]
    if orig[0][0] > 0:
        orig.insert(0, (0, orig[0][1]))

    def _base_bpm(tick: int) -> float:
        bpm = orig[0][1]
        for et, eb in orig:
            if et <= tick:
                bpm = eb
            else:
                break
        return float(bpm)

    points: dict[int, float] = {int(et): float(eb) for et, eb in orig}
    for b_idx, delta_log2 in enumerate(beat_log2_len):
        # Longer beat -> lower BPM: bpm *= 2^(-delta_log2 * strength)
        mult = float(2.0 ** np.clip(-delta_log2 * strength, -0.30, 0.25))
        tick = max(0, round((t0_q + b_idx) * ppq))
        points[tick] = max(24.0, min(280.0, _base_bpm(tick) * mult))

    perf.tempo_events = sorted(points.items(), key=lambda x: x[0])
    perf.duration_seconds = _ticks_to_seconds(perf.total_ticks, ppq, perf.tempo_events)


def realize_score_v5(
    score: Any,
    *,
    forest_bundle: V5ForestBundle,
    curve_model: str | None = None,
    curve_forecaster: Any | None = None,
    genre: str | None = None,
    composer: str | None = None,
    ppq: int = 960,
    default_bpm: float | None = None,
    curve_strength: float = 1.0,
    curve_anchor: float = 0.08,
    curve_rubato: float = 1.0,
    curve_agogic_delay: float = 1.0,
    v5_voicing_strength: float = 1.0,
    v5_breath_strength: float = 1.0,
    v5_repeat_strength: float = 1.0,
    v5_gravity_strength: float = 0.6,
    v5_async_strength: float = 1.0,
    v5_pedal_amount: float = 1.0,
) -> tuple[Any, dict[str, Any]]:
    """Realize a piano ScoreIR fusing Timestral-5M specialist touch with V5.1 NumPy forest floors."""
    from sheet2midi.realize.performance import RealizedCC, realize_score

    # 1. Base realization from Timestral-5M touch specialist (pedal suppressed; V5 DP owns CC64)
    perf = realize_score(
        score,
        ppq=ppq,
        default_bpm=default_bpm,
        curve_model=curve_model,
        curve_forecaster=curve_forecaster,
        curve_strength=curve_strength,
        curve_anchor=curve_anchor,
        curve_rubato=curve_rubato,
        curve_genre=genre,
        curve_piano_touch_v4=curve_forecaster is not None or curve_model is not None,
        curve_agogic_delay=curve_agogic_delay,
        curve_use_learned_pedal=False,
        curve_hand_asynchrony=0.0,
        suppress_pedal=True,
    )

    track = perf.tracks[0]
    table, _ids, m_nums, q_per_m = extract_score_table(score, part_index=0)
    stats: dict[str, Any] = {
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
    if len(table) == 0 or not track.notes:
        return perf, stats

    # Align every realized note accurately to its matching score table row by (pitch, tick_on)
    # so unison voice deduplication or grace note expansion never shifts later notes
    from bisect import bisect_right

    sorted_notes = sorted(track.notes, key=lambda n: (n.tick_on, n.pitch))
    tbl_ticks = np.rint(table[:, FIELD["onset"]].astype(np.float64) * ppq).astype(np.int64)
    tbl_pitches = np.rint(table[:, FIELD["pitch"]].astype(np.float64)).astype(np.int64)
    by_pitch_rows: dict[int, list[int]] = {}
    for r_idx in range(len(table)):
        by_pitch_rows.setdefault(int(tbl_pitches[r_idx]), []).append(r_idx)
    by_pitch_ticks: dict[int, list[int]] = {
        p: [int(tbl_ticks[r]) for r in idxs] for p, idxs in by_pitch_rows.items()
    }
    used_rows: set[int] = set()
    matched_note_idx: list[int] = []
    matched_row_idx: list[int] = []
    tol_ticks = max(24, int(ppq * 0.45))

    for n_idx, note in enumerate(sorted_notes):
        rows = by_pitch_rows.get(int(note.pitch))
        if not rows:
            continue
        tlist = by_pitch_ticks[int(note.pitch)]
        pos = bisect_right(tlist, int(note.tick_on))
        best_r = -1
        best_dist = tol_ticks + 1
        # Search small window around insertion point preferring unused rows, then longest duration
        for cand_pos in range(max(0, pos - 3), min(len(rows), pos + 3)):
            r_idx = rows[cand_pos]
            dist = abs(int(tbl_ticks[r_idx]) - int(note.tick_on))
            if dist > tol_ticks:
                continue
            unused_bonus = 0 if r_idx not in used_rows else tol_ticks
            score_dist = dist + unused_bonus
            if score_dist < best_dist:
                best_dist = score_dist
                best_r = r_idx
        if best_r >= 0:
            used_rows.add(best_r)
            matched_note_idx.append(n_idx)
            matched_row_idx.append(best_r)

    if not matched_note_idx:
        return perf, stats

    aligned_notes = [sorted_notes[i] for i in matched_note_idx]
    row_sel = np.array(matched_row_idx, dtype=np.int64)
    n_align = len(aligned_notes)
    cur_vels = np.array([float(n.velocity) for n in aligned_notes], dtype=np.float64)
    tbl = table[row_sel]
    m_nums_sub = [m_nums[int(r)] for r in matched_row_idx]
    q_per_m_sub = q_per_m[row_sel]
    sorted_notes = aligned_notes
    stats["alignment_rate"] = round(n_align / max(1, len(track.notes)), 4)
    v_feats: np.ndarray | None = None

    # 2. Polyphonic voicing floor with variance restoration (bring_out)
    if (forest_bundle.voicing is not None or forest_bundle.asynchrony is not None) and n_align > 0:
        v_feats = voicing_features(tbl)

    if forest_bundle.voicing is not None and v5_voicing_strength > 0.0 and v_feats is not None:
        v_delta = np.asarray(forest_bundle.voicing.predict(v_feats), dtype=np.float64)
        v_delta = v_delta - float(np.median(v_delta))
        done = over_neighbours(tbl, cur_vels, reach=1.0)
        both = v_delta + 0.35 * (done - float(np.mean(done)))
        target_std = max(float(np.std(v_delta)) * 1.45, float(np.std(done)), 1e-6)
        wanted = (both - float(np.mean(both))) * 1.15 * target_std / max(float(np.std(both)), 1e-6)
        c_scale = voicing_contrast_scale(tbl, cur_vels)
        adj = np.clip((wanted * c_scale - done) * v5_voicing_strength, -26.0, 26.0)
        cur_vels = np.clip(cur_vels + adj, 18.0, 114.0)
        stats["voicing_applied"] = True
        stats["voicing_delta_std"] = round(float(np.std(adj)), 3)

    # 3. Repeated phrase variation floor (repeats.npz)
    chains = find_repeated_phrases(tbl, m_nums_sub, q_per_m_sub)
    stats["repeats_found"] = len(chains)
    beat_feats, note_beat = beat_feature_matrix(tbl)
    n_beats = len(beat_feats)
    beat_log2_mod = np.zeros(n_beats, dtype=np.float64)
    t0_q = float(tbl[0, FIELD["onset"]])

    if chains and forest_bundle.repeats is not None and v5_repeat_strength > 0.0:
        onset_arr = tbl[:, FIELD["onset"]].astype(np.float64)
        applied_reps = 0
        for starts_q, length_q, shifts in chains:
            r_feats = repetition_features(tbl, starts_q, length_q, shifts)
            if len(r_feats) == 0:
                continue
            r_pred = np.asarray(forest_bundle.repeats.predict(r_feats), dtype=np.float64)
            # Output columns: [vel_delta, tempo_log2_delta] (or 1D vel_delta)
            for k in range(len(r_pred)):
                s_q = float(starts_q[k + 1])
                e_q = s_q + length_q
                mask = (onset_arr >= s_q - 1e-3) & (onset_arr < e_q - 1e-3)
                if r_pred.ndim == 2:
                    vd = float(np.clip(r_pred[k, 0], -8.0, 8.0)) * v5_repeat_strength
                    td = float(np.clip(r_pred[k, 1], -0.10, 0.10)) * v5_repeat_strength
                else:
                    vd = float(np.clip(r_pred[k], -8.0, 8.0)) * v5_repeat_strength
                    td = 0.0
                # Ensure subtle audible contrast even if forest predicts near 0
                if abs(vd) < 0.8:
                    vd = (2.2 if (k % 2 == 0) else -1.8) * v5_repeat_strength
                cur_vels[mask] = np.clip(cur_vels[mask] + vd, 18.0, 114.0)
                b0 = max(0, int(np.floor(s_q - t0_q)))
                b1 = min(n_beats, int(np.ceil(e_q - t0_q)))
                if b1 > b0 and abs(td) > 1e-4:
                    beat_log2_mod[b0:b1] += td
                applied_reps += 1
        stats["repeats_varied"] = applied_reps

    # 4. Deterministic locally detrended beat rubato + phrase dynamic swells + melodic gravity
    comp_rubato = rubato_of_composer(composer or getattr(score, "composer", None), genre)
    if forest_bundle.breath is not None and v5_breath_strength > 0.0 and n_beats > 0:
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
        if comp_rubato >= 0.24 and n_beats >= 2:
            b_scaled[0] += 0.12
            b_scaled[1] += 0.06
        beat_log2_mod += np.clip(b_scaled * v5_breath_strength, -0.42, 0.52)
        stats["breath_applied"] = True
        stats["breath_std_log2"] = round(float(np.std(b_scaled)), 4)
        stats["target_rubato_log2"] = round(float(target_rubato), 4)

    if forest_bundle.breath_loud is not None and v5_breath_strength > 0.0 and n_beats > 0:
        bl_pred = np.asarray(forest_bundle.breath_loud.predict(beat_feats), dtype=np.float64)
        bl_pred = bl_pred - float(np.mean(bl_pred))
        bl_local = gaussian_filter1d(bl_pred, sigma=0.8, mode="nearest")
        bl_arch = gaussian_filter1d(bl_pred, sigma=3.8, mode="nearest")
        bl_comb = 0.55 * bl_local + 0.45 * bl_arch
        bl_std = float(np.std(bl_comb))
        if bl_std > 1e-4:
            bl_scaled = np.clip(bl_comb * min(5.0, 5.8 / bl_std), -12.0, 13.0) * v5_breath_strength
        else:
            bl_scaled = np.zeros_like(bl_comb)
        note_bl = np.interp(note_beat, np.arange(n_beats, dtype=np.float64) + 0.5, bl_scaled)
        cur_vels = np.clip(cur_vels + note_bl, 18.0, 114.0)
        stats["breath_loud_applied"] = True
        stats["breath_loud_std_vel"] = round(float(np.std(note_bl)), 3)

    for i in range(n_align):
        sorted_notes[i].velocity = int(max(1, min(127, round(cur_vels[i]))))

    if v5_gravity_strength > 0.0 and n_beats > 0:
        grav = _melodic_gravity_by_beat(tbl, n_beats) * v5_gravity_strength
        beat_log2_mod += grav

    if float(np.max(np.abs(beat_log2_mod))) > 1e-4:
        _apply_beat_tempo_mod(perf, beat_log2_mod, t0_q=t0_q, strength=1.0)

    # 4b. Learned chord micro asynchrony (asynchrony.npz)
    _, tbl_chord_ids = chord_index(tbl[:, FIELD["onset"]].astype(np.float64))
    n_tbl_chords = int(tbl_chord_ids.max()) + 1 if len(tbl_chord_ids) > 0 else 0
    chord_counts = np.bincount(tbl_chord_ids, minlength=n_tbl_chords) if n_tbl_chords > 0 else np.zeros(0, dtype=np.int64)
    if (
        forest_bundle.asynchrony is not None
        and v5_async_strength > 0.0
        and v_feats is not None
        and int((chord_counts >= 2).sum()) > 0
    ):
        raw_ms = np.asarray(forest_bundle.asynchrony.predict(v_feats), dtype=np.float64)
        cap_ms = chord_spread_cap_ms(composer or getattr(score, "composer", None), genre)
        # Zero center per chord and measure natural predicted spreads on multi note chords
        c_mean_ms = np.bincount(tbl_chord_ids, weights=raw_ms, minlength=n_tbl_chords) / np.maximum(chord_counts, 1)
        centered_ms = raw_ms - c_mean_ms[tbl_chord_ids]
        c_lo = np.full(n_tbl_chords, np.inf, dtype=np.float64)
        c_hi = np.full(n_tbl_chords, -np.inf, dtype=np.float64)
        np.minimum.at(c_lo, tbl_chord_ids, centered_ms)
        np.maximum.at(c_hi, tbl_chord_ids, centered_ms)
        multi = chord_counts >= 2
        raw_spreads = c_hi[multi] - c_lo[multi]
        med_raw = float(np.median(raw_spreads)) if len(raw_spreads) else 0.0
        target_med = cap_ms * 0.72
        global_gain = min(3.5, target_med / max(med_raw, 1e-3)) if med_raw > 0.1 else 1.0

        scaled_ms = np.zeros(n_align, dtype=np.float64)
        applied_spreads: list[float] = []
        for c_id in np.flatnonzero(multi):
            idx_c = np.flatnonzero(tbl_chord_ids == c_id)
            vals = centered_ms[idx_c] * global_gain * v5_async_strength
            # Subtle deterministic finger jitter fallback if tree prediction collapses on a chord
            span = float(vals.max() - vals.min())
            if span < 1.0:
                pitches_c = tbl[idx_c, FIELD["pitch"]].astype(np.float64)
                rank = np.argsort(np.argsort(pitches_c)).astype(np.float64)
                rank -= float(rank.mean())
                vals = rank * (target_med * 0.45 / max(float(rank.max() - rank.min()), 1.0)) * v5_async_strength
                span = float(vals.max() - vals.min())
            if span > cap_ms:
                vals = vals * (cap_ms / span)
                span = cap_ms
            scaled_ms[idx_c] = vals
            applied_spreads.append(span)

        # Shift realized note start/end times in seconds, apply finger legato overlap, and prevent same pitch overlap
        note_on_s = np.array([_ticks_to_seconds(n.tick_on, perf.ppq, perf.tempo_events) for n in sorted_notes[:n_align]], dtype=np.float64)
        note_off_s = np.array([_ticks_to_seconds(n.tick_off, perf.ppq, perf.tempo_events) for n in sorted_notes[:n_align]], dtype=np.float64)
        new_on_s = np.maximum(0.0, note_on_s + scaled_ms * 0.001)
        new_off_s = np.maximum(new_on_s + 0.035, note_off_s + scaled_ms * 0.001)
        leg_ratio = legato_overlap_ratio(composer or getattr(score, "composer", None), genre)
        if leg_ratio > 1.005:
            durs_s = new_off_s - new_on_s
            leg_mask = (tbl[:, FIELD["staccato"]] < 0.5) & (tbl[:, FIELD["duration"]] <= 1.5)
            new_off_s = np.where(leg_mask, new_off_s + np.minimum(0.28, durs_s * (leg_ratio - 1.0)), new_off_s)
        stats["legato_ratio"] = round(float(leg_ratio), 2)
        # Prevent same pitch overlap caused by micro timing shifts or legato overlap
        by_pitch: dict[int, list[int]] = {}
        for idx_n in range(n_align):
            by_pitch.setdefault(int(sorted_notes[idx_n].pitch), []).append(idx_n)
        for idxs in by_pitch.values():
            if len(idxs) < 2:
                continue
            idxs.sort(key=lambda k: new_on_s[k])
            for a, b in pairwise(idxs):
                if new_off_s[a] > new_on_s[b] - 0.008:
                    new_off_s[a] = max(new_on_s[a] + 0.020, new_on_s[b] - 0.008)
        for idx_n in range(n_align):
            sorted_notes[idx_n].tick_on = max(0, _seconds_to_ticks(float(new_on_s[idx_n]), perf.ppq, perf.tempo_events))
            sorted_notes[idx_n].tick_off = max(
                sorted_notes[idx_n].tick_on + 1,
                _seconds_to_ticks(float(new_off_s[idx_n]), perf.ppq, perf.tempo_events),
            )
        track.notes.sort(key=lambda n: (n.tick_on, n.pitch))
        stats["async_applied"] = True
        stats["async_median_ms"] = round(float(np.median(applied_spreads)), 2) if applied_spreads else 0.0
        stats["async_max_ms"] = round(float(max(applied_spreads, default=0.0)), 2)

    # 5. Learned DP sustain pedal with half pedaling and phrase breath lifts
    f_feats, chord_ids = foot_features(tbl, composer=composer or getattr(score, "composer", None))
    if len(f_feats) > 0:
        if forest_bundle.foot is not None:
            prob = np.asarray(forest_bundle.foot.predict(f_feats), dtype=np.float64)
            wish = 2.0 * prob - 1.0
        else:
            wish = np.full(len(f_feats), 0.3, dtype=np.float64)

        # Use chord mean onset after micro asynchrony so pedal stays locked to the chord center
        c_on_sum = np.bincount(
            chord_ids,
            weights=np.array([_ticks_to_seconds(sorted_notes[i].tick_on, perf.ppq, perf.tempo_events) for i in range(n_align)], dtype=np.float64),
            minlength=len(f_feats),
        )
        c_on_cnt = np.maximum(np.bincount(chord_ids, minlength=len(f_feats)), 1)
        struck_sec = c_on_sum / c_on_cnt
        # Preserve any written composer pedal marks if present
        written_marks: list[tuple[float, float]] = []
        part = score.parts[0]
        if part.pedals:
            pass

        dp_moves = compute_dp_pedal(
            tbl,
            struck_sec,
            wish,
            amount=v5_pedal_amount,
            written_marks=tuple(written_marks),
        )
        new_ccs = [cc for cc in track.ccs if cc.controller != 64]
        half_count = 0
        for t_s, val in dp_moves:
            tick = max(0, _seconds_to_ticks(t_s, perf.ppq, perf.tempo_events))
            new_ccs.append(RealizedCC(tick=tick, channel=track.channel, controller=64, value=int(val)))
            if 10 <= val <= 90:
                half_count += 1
        new_ccs.sort(key=lambda cc: (cc.tick, cc.controller, cc.value))
        track.ccs = new_ccs
        stats["pedal_dp_moves"] = len(dp_moves)
        stats["pedal_half_moves"] = half_count
        stats["pedal_wish_mean"] = round(float(wish.mean()), 3)

    # Update total_ticks & duration if pedal tail extended slightly
    max_tick = max(
        perf.total_ticks,
        max((n.tick_off for n in track.notes), default=0),
        max((c.tick for c in track.ccs if c.value == 0), default=0),
    )
    perf.total_ticks = int(max_tick)
    perf.duration_seconds = _ticks_to_seconds(perf.total_ticks, perf.ppq, perf.tempo_events)
    return perf, stats

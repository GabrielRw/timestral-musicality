"""Pure stdlib score to performance MIDI aligner and windowed dataset builder."""

from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Union

from ..ingest.musicxml import load_musicxml
from ..midi.smf import decode_midi_ccs, decode_midi_notes, parse_midi, write_midi
from ..profiles import resolve_profile
from ..realize.dynamics import DynamicCurvePlanner, level_to_cc, level_to_velocity
from ..realize.performance import RealizedCC, RealizedNote, realize_score
from ..realize.tempo import TempoMap
from ..realize.timeline import build_play_notes, unroll_part_measures
from ..realize.timestral_curves import (
    CATEGORICAL_COVARIATE_NAMES,
    CONTINUOUS_COVARIATE_NAMES,
    TARGET_CHANNEL_NAMES,
    derive_phrase_ranges,
    extract_rich_covariates,
    meter_weight_and_phase,
)
from ..schema import ScoreIR


def _clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def _load_score_any(path: Path) -> ScoreIR:
    if path.suffix.lower() == ".json":
        return ScoreIR.load_json(path)
    return load_musicxml(path)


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


def _smooth_series(values: list[float], radius: int = 1) -> list[float]:
    if len(values) < 3 or radius <= 0:
        return list(values)
    out: list[float] = []
    for i in range(len(values)):
        lo = max(0, i - radius)
        hi = min(len(values), i + radius + 1)
        valid = [v for v in values[lo:hi] if math.isfinite(v)]
        out.append(sum(valid) / len(valid) if valid else values[i])
    return out


def _align_notes_dp(
    score_pitches: list[int],
    perf_pitches: list[int],
) -> list[tuple[int, int]]:
    """Monotonic pitch aware Needleman Wunsch alignment returning matched (score_i, perf_j) pairs."""
    n = len(score_pitches)
    m = len(perf_pitches)
    if n == 0 or m == 0:
        return []
    # For very long scores, fall back to banded monotonic greedy pitch matcher
    if n * m > 1_200_000:
        pairs: list[tuple[int, int]] = []
        j_cursor = 0
        for i, sp in enumerate(score_pitches):
            hi = min(m, j_cursor + 12)
            found = -1
            for j in range(j_cursor, hi):
                if perf_pitches[j] == sp:
                    found = j
                    break
            if found >= 0:
                pairs.append((i, found))
                j_cursor = found + 1
        return pairs

    match_ok = 3.0
    match_bad = -4.0
    gap = -1.5

    # Store traceback directions as compact bytes: 0=diag, 1=up(skip score), 2=left(skip perf)
    prev = [j * gap for j in range(m + 1)]
    trace = bytearray((n + 1) * (m + 1))
    stride = m + 1
    for j in range(1, m + 1):
        trace[j] = 2

    for i in range(1, n + 1):
        sp = score_pitches[i - 1]
        cur = [0.0] * (m + 1)
        cur[0] = i * gap
        row_off = i * stride
        trace[row_off] = 1
        for j in range(1, m + 1):
            sub = match_ok if sp == perf_pitches[j - 1] else match_bad
            s_diag = prev[j - 1] + sub
            s_up = prev[j] + gap
            s_left = cur[j - 1] + gap
            if s_diag >= s_up and s_diag >= s_left:
                cur[j] = s_diag
                trace[row_off + j] = 0
            elif s_up >= s_left:
                cur[j] = s_up
                trace[row_off + j] = 1
            else:
                cur[j] = s_left
                trace[row_off + j] = 2
        prev = cur

    matched: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        d = trace[i * stride + j]
        if d == 0 and i > 0 and j > 0:
            if score_pitches[i - 1] == perf_pitches[j - 1]:
                matched.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif d == 1 and i > 0:
            i -= 1
        else:
            j -= 1
    matched.reverse()
    return matched


@dataclass
class AlignedPerformance:
    piece_id: str
    composer: str
    instrument: str
    style_id: int
    step_quarters: Fraction
    targets: list[list[float]]
    known_covariates: list[list[float]]
    categorical_known_covariates: list[list[float]]
    matched_notes: int
    total_score_notes: int
    alignment_rate: float


def _interpolate_on_grid(
    samples: list[tuple[float, float]],
    n_steps: int,
    step_f: float,
    default_val: float,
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
            frac = (q - q0) / span
            out.append(v0 + (v1 - v0) * frac)
    return out


def align_score_to_performance(
    score: ScoreIR,
    midi_input: Union[bytes, str, Path],
    *,
    piece_id: str = "",
    composer: str = "unknown",
    style_id: int = 0,
    step_quarters: Fraction = Fraction(1, 2),
) -> AlignedPerformance:
    """Align a ScoreIR part 0 against a human or synthetic MIDI performance into 5 residual tracks."""
    if not score.parts:
        raise ValueError("Score contains no parts to align.")
    raw_midi = midi_input if isinstance(midi_input, (bytes, bytearray)) else Path(midi_input).read_bytes()
    info = parse_midi(bytes(raw_midi))
    ppq = int(info["ppq"])
    tempo_changes = list(info.get("tempo_changes") or [])
    perf_notes = decode_midi_notes(bytes(raw_midi))
    perf_ccs = decode_midi_ccs(bytes(raw_midi), controllers={2, 11})

    part = score.parts[0]
    profile = resolve_profile(part.instrument)
    transpose = (
        profile.transpose_semitones
        if part.transpose_semitones == 0 and profile.transpose_semitones != 0
        else part.transpose_semitones
    )
    unrolled = unroll_part_measures(part.measures)
    play_notes, slur_spans = build_play_notes(part, unrolled)
    dyn_planner = DynamicCurvePlanner(part, unrolled, default_dynamic="mf")
    tempo_map = TempoMap(score, unrolled)
    total_q = tempo_map.total_quarters

    ordered_score = sorted(play_notes, key=lambda n: (n.onset, n.pitch.midi))
    score_pitches = [max(0, min(127, n.pitch.midi + transpose)) for n in ordered_score]
    perf_pitches = [int(n["pitch"]) for n in perf_notes]
    matched_pairs = _align_notes_dp(score_pitches, perf_pitches)

    known_covs, cat_covs = extract_rich_covariates(
        play_notes,
        slur_spans,
        dyn_planner,
        tempo_map,
        total_q,
        instrument=part.instrument,
        style_id=style_id,
        step_quarters=step_quarters,
    )
    n_steps = len(known_covs[0])
    step_f = float(step_quarters)

    log_ioi_samples: list[tuple[float, float]] = []
    micro_samples: list[tuple[float, float]] = []
    vel_samples: list[tuple[float, float]] = []
    art_samples: list[tuple[float, float]] = []

    if matched_pairs:
        perf_times_on = [_tick_to_seconds(int(perf_notes[j]["tick_on"]), ppq, tempo_changes) for _, j in matched_pairs]
        perf_times_off = [_tick_to_seconds(int(perf_notes[j]["tick_off"]), ppq, tempo_changes) for _, j in matched_pairs]
        score_on_q = [float(ordered_score[i].onset) for i, _ in matched_pairs]
        score_dur_q = [max(0.0625, float(ordered_score[i].duration)) for i, _ in matched_pairs]
        score_on_s = [tempo_map.quarters_to_seconds(ordered_score[i].onset) for i, _ in matched_pairs]
        score_dur_s = [
            max(0.04, tempo_map.quarters_to_seconds(ordered_score[i].onset + ordered_score[i].duration) - score_on_s[k])
            for k, (i, _) in enumerate(matched_pairs)
        ]

        # Group matched score notes by onset so simultaneous chord tones never skew IOIs or local medians
        onset_groups: list[list[int]] = []
        for k in range(len(matched_pairs)):
            if onset_groups and abs(score_on_q[k] - score_on_q[onset_groups[-1][0]]) <= 1e-4:
                onset_groups[-1].append(k)
            else:
                onset_groups.append([k])

        g_score_q = [score_on_q[g[0]] for g in onset_groups]
        g_score_s = [score_on_s[g[0]] for g in onset_groups]
        g_perf_s = [sum(perf_times_on[k] for k in g) / len(g) for g in onset_groups]
        g_sec_per_q = [
            max(0.15, sum(score_dur_s[k] / score_dur_q[k] for k in g) / len(g))
            for g in onset_groups
        ]

        # Estimate global linear tempo stretch factor from median group sec/quarter ratio
        pair_ratios: list[float] = []
        for gi in range(len(onset_groups) - 1):
            dq = g_score_q[gi + 1] - g_score_q[gi]
            dt = g_perf_s[gi + 1] - g_perf_s[gi]
            nom_dt = max(1e-4, g_score_s[gi + 1] - g_score_s[gi])
            if dq > 0.05 and dt > 0.01:
                pair_ratios.append(dt / nom_dt)
        global_scale = sorted(pair_ratios)[len(pair_ratios) // 2] if pair_ratios else 1.0
        global_scale = max(0.4, min(2.5, global_scale))

        for gi in range(len(onset_groups) - 1):
            dq = g_score_q[gi + 1] - g_score_q[gi]
            dt = g_perf_s[gi + 1] - g_perf_s[gi]
            nom_dt = max(1e-4, (g_score_s[gi + 1] - g_score_s[gi]) * global_scale)
            if dq > 0.05 and dt > 0.01:
                lr = _clamp(math.log(dt / nom_dt), -0.16, 0.16)
                log_ioi_samples.append((g_score_q[gi], lr))

        # Compute group timing deviation relative to globally scaled nominal onset
        g_raw_dt_q: list[float] = []
        for gi in range(len(onset_groups)):
            expected_s = g_score_s[gi] * global_scale
            sec_per_q = max(0.15, g_sec_per_q[gi] * global_scale)
            g_raw_dt_q.append((g_perf_s[gi] - expected_s) / sec_per_q)

        # Center timing residuals with a local group median so macro rubato stays in log_ioi_ratio
        for gi, group in enumerate(onset_groups):
            lo = max(0, gi - 2)
            hi = min(len(g_raw_dt_q), gi + 3)
            window = sorted(g_raw_dt_q[lo:hi])
            local_med = window[len(window) // 2]
            micro_q = _clamp(g_raw_dt_q[gi] - local_med, -0.05, 0.05)
            micro_samples.append((g_score_q[gi], micro_q))

            for k in group:
                si, pj = matched_pairs[k]
                base_vel = level_to_velocity(dyn_planner.level_at(ordered_score[si].onset))
                vel_norm = _clamp((int(perf_notes[pj]["velocity"]) - base_vel) / 14.0, -1.0, 1.0)
                vel_samples.append((score_on_q[k], vel_norm))

                actual_dur_s = max(0.02, perf_times_off[k] - perf_times_on[k])
                nom_dur_s = max(0.03, score_dur_s[k] * global_scale * profile.default_gate)
                art_ratio = _clamp(math.log(actual_dur_s / nom_dur_s), -0.25, 0.25)
                art_samples.append((score_on_q[k], art_ratio))

    log_ioi_grid = _smooth_series(_interpolate_on_grid(log_ioi_samples, n_steps, step_f, 0.0), radius=1)
    micro_grid = _smooth_series(_interpolate_on_grid(micro_samples, n_steps, step_f, 0.0), radius=0)
    vel_grid = _smooth_series(_interpolate_on_grid(vel_samples, n_steps, step_f, 0.0), radius=1)
    art_grid = _smooth_series(_interpolate_on_grid(art_samples, n_steps, step_f, 0.0), radius=1)

    # CC11 or CC2 expression residual; mark NaN if performance lacks continuous expression CC
    cc_pref = [c for c in perf_ccs if int(c["controller"]) == 11]
    if len(cc_pref) < 2:
        cc_pref = [c for c in perf_ccs if int(c["controller"]) == 2]

    if len(cc_pref) >= 2:
        cc_samples: list[tuple[float, float]] = []
        for c in cc_pref:
            q_val = float(c["tick"]) / max(1, ppq)
            base_cc = level_to_cc(dyn_planner.level_at(Fraction(q_val).limit_denominator(1920)))
            cc_res = _clamp((int(c["value"]) - base_cc) / 16.0, -1.0, 1.0)
            cc_samples.append((q_val, cc_res))
        cc_grid = _smooth_series(_interpolate_on_grid(cc_samples, n_steps, step_f, 0.0), radius=1)
    else:
        cc_grid = [math.nan] * n_steps

    rate = round(len(matched_pairs) / max(1, len(ordered_score)), 4)
    return AlignedPerformance(
        piece_id=piece_id or score.title,
        composer=composer or (score.composer or "unknown"),
        instrument=part.instrument,
        style_id=style_id,
        step_quarters=step_quarters,
        targets=[log_ioi_grid, micro_grid, vel_grid, art_grid, cc_grid],
        known_covariates=known_covs,
        categorical_known_covariates=cat_covs,
        matched_notes=len(matched_pairs),
        total_score_notes=len(ordered_score),
        alignment_rate=rate,
    )


def _json_safe_float(val: float) -> Union[float, None]:
    if math.isnan(val) or math.isinf(val):
        return None
    return round(val, 5)


def slice_training_windows(
    aligned: AlignedPerformance,
    context_len: int = 48,
    horizon_len: int = 24,
    stride: int = 12,
) -> list[dict[str, Any]]:
    """Slice an AlignedPerformance into overlapping (context, horizon) training windows."""
    total_len = len(aligned.targets[0]) if aligned.targets else 0
    win_len = context_len + horizon_len
    if total_len < win_len:
        # Adapt down once for short fixture pieces so they still yield one window
        if total_len < 12:
            return []
        eff_ctx = max(4, (total_len * 2) // 3)
        eff_hor = total_len - eff_ctx
        if eff_hor < 2:
            return []
        starts = [0]
    else:
        eff_ctx = context_len
        eff_hor = horizon_len
        step = max(1, stride)
        starts = list(range(0, total_len - win_len + 1, step))
        if starts[-1] != total_len - win_len:
            starts.append(total_len - win_len)

    windows: list[dict[str, Any]] = []
    for s in starts:
        c_end = s + eff_ctx
        h_end = c_end + eff_hor
        windows.append(
            {
                "piece_id": aligned.piece_id,
                "composer": aligned.composer,
                "style_id": aligned.style_id,
                "context": [[_json_safe_float(v) for v in ch[s:c_end]] for ch in aligned.targets],
                "target": [[_json_safe_float(v) for v in ch[c_end:h_end]] for ch in aligned.targets],
                "known_covariates": [[round(v, 5) for v in ch[s:h_end]] for ch in aligned.known_covariates],
                "categorical_known_covariates": [
                    [int(round(v)) for v in ch[s:h_end]] for ch in aligned.categorical_known_covariates
                ],
            }
        )
    return windows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")


def _load_manifest_entries(manifest_path: Path) -> list[dict[str, Any]]:
    suffix = manifest_path.suffix.lower()
    if suffix == ".json":
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return list(data.get("entries", []))
        return list(data)
    rows: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append(dict(row))
    return rows


def build_dataset_from_manifest(
    manifest_path: Union[str, Path],
    out_dir: Union[str, Path],
    *,
    context_len: int = 48,
    horizon_len: int = 24,
    stride: int = 12,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Align manifest pairs and split strictly by piece group into train.jsonl and val.jsonl."""
    m_path = Path(manifest_path)
    base_dir = m_path.parent
    entries = _load_manifest_entries(m_path)
    if not entries:
        raise ValueError(f"Manifest {m_path} contains no entries.")

    grouped_windows: dict[str, list[dict[str, Any]]] = {}
    alignment_rates: list[float] = []
    for entry in entries:
        s_path = Path(entry["score_path"])
        p_path = Path(entry["midi_path"])
        if not s_path.is_absolute():
            s_path = base_dir / s_path
        if not p_path.is_absolute():
            p_path = base_dir / p_path
        score = _load_score_any(s_path)
        piece_id = str(entry.get("piece_id") or s_path.stem)
        composer = str(entry.get("composer") or score.composer or "unknown")
        style_id = int(entry.get("style_id", 0))
        aligned = align_score_to_performance(
            score,
            p_path,
            piece_id=piece_id,
            composer=composer,
            style_id=style_id,
        )
        alignment_rates.append(aligned.alignment_rate)
        wins = slice_training_windows(aligned, context_len=context_len, horizon_len=horizon_len, stride=stride)
        if wins:
            group_key = f"{composer}::{piece_id}"
            grouped_windows.setdefault(group_key, []).extend(wins)

    groups = sorted(grouped_windows.keys())
    rng = random.Random(seed)
    rng.shuffle(groups)
    n_val = max(1, int(round(len(groups) * val_ratio))) if len(groups) >= 2 else 0
    val_groups = set(groups[:n_val])

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for g in groups:
        if g in val_groups:
            val_rows.extend(grouped_windows[g])
        else:
            train_rows.extend(grouped_windows[g])

    dest = Path(out_dir)
    _write_jsonl(dest / "train.jsonl", train_rows)
    _write_jsonl(dest / "val.jsonl", val_rows)

    summary = {
        "target_channels": list(TARGET_CHANNEL_NAMES),
        "continuous_covariates": list(CONTINUOUS_COVARIATE_NAMES),
        "categorical_covariates": list(CATEGORICAL_COVARIATE_NAMES),
        "context_len": context_len,
        "horizon_len": horizon_len,
        "stride": stride,
        "entries": len(entries),
        "groups_total": len(groups),
        "groups_train": len(groups) - len(val_groups),
        "groups_val": len(val_groups),
        "train_windows": len(train_rows),
        "val_windows": len(val_rows),
        "mean_alignment_rate": round(sum(alignment_rates) / max(1, len(alignment_rates)), 4),
    }
    (dest / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _phrase_pos_at(q: Fraction, phrase_ranges: list[tuple[Fraction, Fraction]]) -> float:
    for ps, pe in phrase_ranges:
        if ps <= q <= pe and pe > ps:
            return float(q - ps) / float(pe - ps)
    return 0.5


def _synthesize_human_midi(
    score: ScoreIR,
    style_id: int,
    rng: random.Random,
    ppq: int = 960,
) -> bytes:
    """Synthesize a meter and phrase aware expressive performance MIDI in one of 3 distinct styles."""
    base_perf = realize_score(score, ppq=ppq)
    if not base_perf.tracks or not score.parts:
        return write_midi(base_perf)

    part = score.parts[0]
    unrolled = unroll_part_measures(part.measures)
    play_notes, slur_spans = build_play_notes(part, unrolled)
    tempo_map = TempoMap(score, unrolled)
    phrase_ranges = derive_phrase_ranges(play_notes, slur_spans, tempo_map.total_quarters)
    measure_meters = tempo_map.measure_meters

    # Distinct style profiles:
    # 0: classical balanced, 1: romantic wide rubato + lush CC11 + legato, 2: baroque crisp detached + strong downbeats
    s_idx = style_id % 3
    rubato_gain = {0: 0.028, 1: 0.080, 2: 0.012}[s_idx]
    leap_scale = {0: 1.0, 1: 1.35, 2: 0.70}[s_idx]
    offbeat_push = {0: -8.0, 1: -12.0, 2: -6.0}[s_idx]
    vel_gain = {0: 7.5, 1: 11.5, 2: 12.5}[s_idx]
    beat_vel_weight = {0: 0.25, 1: 0.15, 2: 0.50}[s_idx]
    cc_gain = {0: 7.5, 1: 15.0, 2: 6.5}[s_idx]
    gate_bias = {0: 0.96, 1: 1.08, 2: 0.80}[s_idx]

    tr = base_perf.tracks[0]
    ordered_notes = sorted(tr.notes, key=lambda x: (x.tick_on, x.pitch))
    pitches = [n.pitch for n in ordered_notes]
    mean_p = sum(pitches) / len(pitches) if pitches else 60.0

    # Group simultaneous notes so chord tones share timing shifts and leap intervals reflect voice motion
    note_groups: list[list[RealizedNote]] = []
    for n in ordered_notes:
        if note_groups and abs(n.tick_on - note_groups[-1][0].tick_on) <= 2:
            note_groups[-1].append(n)
        else:
            note_groups.append([n])

    new_notes: list[RealizedNote] = []
    drift_ticks = 0.0
    prev_group_pitch = mean_p
    meter_cursor = 0

    for group in note_groups:
        g_tick = group[0].tick_on
        q_pos = Fraction(g_tick, ppq).limit_denominator(48)
        phrase_phase = _phrase_pos_at(q_pos, phrase_ranges)
        arch = math.sin(math.pi * _clamp(phrase_phase, 0.0, 1.0))
        beat_accent, _, _, meter_cursor = meter_weight_and_phase(q_pos, measure_meters, meter_cursor)
        is_on_beat = beat_accent > 0.0

        top_pitch = max(n.pitch for n in group)
        interval_in = top_pitch - prev_group_pitch
        pitch_z = _clamp((top_pitch - mean_p) / 8.0, -1.5, 1.5)

        # Phrase end ritardando, melodic peak stretch, and smooth arch rubato
        rit_term = 0.0
        if phrase_phase > 0.75:
            rit_term = rubato_gain * 1.45 * ((phrase_phase - 0.75) / 0.25)
        peak_stretch = (rubato_gain * 0.65) if (arch > 0.75 and pitch_z > 0.5) else 0.0
        local_rub = rubato_gain * (0.45 - arch) + rit_term + peak_stretch
        drift_ticks = _clamp(drift_ticks * 0.84 + local_rub * ppq * 0.16, -42.0, 42.0)

        # Predictable musical micro timing: agogic delay on upward leaps, forward push on weak offbeats
        agogic = 0.0
        if interval_in >= 4.0:
            agogic = _clamp(10.0 + (interval_in - 4.0) * 1.5, 10.0, 22.0) * leap_scale
        offbeat_dt = 0.0
        if not is_on_beat:
            offbeat_dt = offbeat_push * (0.7 + 0.3 * (1.0 - arch))
        peak_micro = 9.0 * leap_scale if (arch > 0.75 and pitch_z > 0.5) else 0.0
        micro_noise = rng.uniform(-1.5, 1.5)

        shift = int(round(drift_ticks + agogic + offbeat_dt + peak_micro + micro_noise))
        taper = 1.0 - 0.45 * ((phrase_phase - 0.75) / 0.25) if phrase_phase > 0.75 else 1.0

        for n in group:
            n_pitch_z = _clamp((n.pitch - mean_p) / 8.0, -1.5, 1.5)
            t_on = max(0, n.tick_on + shift)
            raw_dur = max(24, n.tick_off - n.tick_on)
            eff_gate = gate_bias * (1.0 + 0.07 * arch - 0.05 * beat_accent + (0.04 if s_idx == 1 and interval_in >= 4.0 else 0.0))
            t_off = max(t_on + 16, t_on + int(round(raw_dur * eff_gate)))

            v_shape = (0.50 * arch * taper) + (0.35 * n_pitch_z) + (beat_vel_weight * beat_accent)
            if interval_in >= 4.0:
                v_shape += 0.20
            v_delta = int(round(vel_gain * v_shape + rng.uniform(-1.0, 1.0)))
            vel = max(1, min(127, n.velocity + v_delta))
            new_notes.append(RealizedNote(tick_on=t_on, tick_off=t_off, channel=n.channel, pitch=n.pitch, velocity=vel))

        prev_group_pitch = top_pitch

    # Build rich CC11 contour tied to real score phrases and phrase end taper
    base_cc_map = {cc.tick: cc.value for cc in tr.ccs if cc.controller == 11}
    new_ccs: list[RealizedCC] = [cc for cc in tr.ccs if cc.controller != 11]
    step_ticks = max(120, ppq // 2)
    last_cc11 = 72
    for tick in range(0, max(step_ticks, base_perf.total_ticks + 1), step_ticks):
        if tick in base_cc_map:
            last_cc11 = base_cc_map[tick]
        q_pos = Fraction(tick, ppq).limit_denominator(48)
        phrase_phase = _phrase_pos_at(q_pos, phrase_ranges)
        arch = math.sin(math.pi * _clamp(phrase_phase, 0.0, 1.0))
        taper = 1.0 - 0.55 * ((phrase_phase - 0.75) / 0.25) if phrase_phase > 0.75 else 1.0
        if s_idx == 2:
            contour = 0.6 if phrase_phase < 0.5 else -0.2
        else:
            contour = arch * taper - 0.35
        val = max(1, min(127, int(round(last_cc11 + cc_gain * contour + rng.uniform(-0.8, 0.8)))))
        new_ccs.append(RealizedCC(tick=tick, channel=tr.channel, controller=11, value=val))

    tr.notes = new_notes
    tr.ccs = new_ccs
    return write_midi(base_perf)


def generate_synthetic_human_dataset(
    score_paths: list[Path],
    out_dir: Union[str, Path],
    *,
    styles: int = 3,
    context_len: int = 32,
    horizon_len: int = 16,
    stride: int = 8,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate aligned multi style synthetic human performances for pipeline testing and warm start."""
    if not score_paths:
        raise ValueError("At least one score path is required.")
    dest = Path(out_dir)
    midi_dir = dest / "synthetic_midi"
    midi_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    manifest_entries: list[dict[str, Any]] = []

    for s_path in sorted(score_paths):
        score = _load_score_any(s_path)
        for style_id in range(max(1, int(styles))):
            mid_bytes = _synthesize_human_midi(score, style_id, rng)
            mid_out = midi_dir / f"{s_path.stem}_style{style_id}.mid"
            mid_out.write_bytes(mid_bytes)
            manifest_entries.append(
                {
                    "piece_id": s_path.stem,
                    "composer": score.composer or "unknown",
                    "style_id": style_id,
                    "score_path": str(s_path.resolve()),
                    "midi_path": str(mid_out.resolve()),
                }
            )

    manifest_path = dest / "manifest.json"
    manifest_path.write_text(json.dumps({"entries": manifest_entries}, indent=2) + "\n", encoding="utf-8")
    return build_dataset_from_manifest(
        manifest_path,
        dest,
        context_len=context_len,
        horizon_len=horizon_len,
        stride=stride,
        val_ratio=val_ratio,
        seed=seed,
    )

"""Global dynamic programming sustain pedal optimizer with half pedaling and breath lifts.

Adapted from microbians/humanizer (MIT License, https://github.com/microbians/humanizer).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .score_features import FIELD, chord_index

CHANGE_COST = 1.2
REASONS: dict[str, float] = {"bass": 0.6, "downbeat": 1.2, "phrase": 0.8, "beat": 0.6}
SEMITONE_BLUR = 0.35
TONE_BLUR = 0.12
LOW_PITCH_CUTOFF = 55
LOW_WEIGHT = 1.0
LONGEST_CHORDS = 72
LONGEST_SECONDS = 7.0
REST_SECONDS = 0.25
LONG_NOTE_RATIO = 1.9
FORBIDDEN_COST = 50.0
MUDDY_BLUR = 0.55
DOWN_VAL = 127
HALF_VAL = 58
UP_VAL = 0
HALF_MIN_SEGMENT_SEC = 0.45
PEDAL_LEVEL = -0.1
DRY_STACCATO = 0.45
TOUCH_MARGIN = 0.5
TOUCH_SECONDS = 0.30
PHRASE_SHARE = 0.4
PIECE_SHARE = 0.3
BREATH_LIFT_SEC = 0.06


def _analyze_chords(table: np.ndarray, struck_sec: np.ndarray) -> dict[str, np.ndarray]:
    onsets, chord = chord_index(table[:, FIELD["onset"]].astype(np.float64))
    size = len(onsets)
    bass = np.full(size, 200.0, dtype=np.float64)
    end_q = np.zeros(size, dtype=np.float64)
    np.minimum.at(bass, chord, table[:, FIELD["pitch"]].astype(np.float64))
    np.maximum.at(end_q, chord, (table[:, FIELD["onset"]] + table[:, FIELD["duration"]]).astype(np.float64))
    ended = np.maximum.accumulate(end_q)

    counts = np.maximum(np.bincount(chord, minlength=size), 1)
    dry = np.bincount(chord, table[:, FIELD["staccato"]] > 0.5, minlength=size) / counts
    fermata = np.bincount(chord, table[:, FIELD["fermata"]] > 0.5, minlength=size) / counts
    downbeat = np.bincount(chord, table[:, FIELD["is_downbeat"]] > 0.5, minlength=size) > 0
    beat = np.bincount(chord, table[:, FIELD["is_beat"]] > 0.5, minlength=size) > 0

    gaps = np.append(np.diff(struck_sec), 1.5)
    usual = np.array([float(np.median(gaps[max(0, k - 6) : k + 7])) for k in range(size)], dtype=np.float64)
    pace = np.append(np.diff(struck_sec) / np.maximum(np.diff(onsets), 1e-3), 0.5)
    silence = np.append((onsets[1:] - ended[:-1]) * pace[:-1], 0.0)
    lowest = np.array([float(bass[max(0, k - 4) : k + 4].min()) for k in range(size)], dtype=np.float64)
    new_bass = np.concatenate([[True], np.abs(np.diff(bass)) > 0.5]) & (bass <= lowest + 7.0)
    raw_phrase = (silence > REST_SECONDS) | (gaps > LONG_NOTE_RATIO * np.maximum(usual, 0.05)) | (fermata > 0)
    phrase = np.concatenate([[True], raw_phrase[:-1]])

    return {
        "onsets": onsets,
        "chord": chord,
        "silence": silence,
        "bass": bass,
        "new_bass": new_bass,
        "downbeat": downbeat,
        "beat": beat,
        "phrase": phrase,
        "dry": dry,
    }


def _find_change_points(
    table: np.ndarray,
    struck_sec: np.ndarray,
    written_marks: tuple[tuple[float, float], ...] = (),
) -> tuple[np.ndarray, dict[str, Any]]:
    seen = _analyze_chords(table, struck_sec)
    size = len(struck_sec)
    onsets = seen["onsets"]

    toll = np.full(size, CHANGE_COST, dtype=np.float64)
    toll -= REASONS["bass"] * seen["new_bass"]
    toll -= REASONS["downbeat"] * seen["downbeat"]
    toll -= REASONS["phrase"] * seen["phrase"]
    toll -= REASONS["beat"] * seen["beat"]
    toll = np.maximum(toll, 0.05)

    for begin_q, end_q in written_marks:
        inside = (onsets > begin_q + 1e-3) & (onsets < end_q - 1e-3)
        toll[inside] += FORBIDDEN_COST

    pitches: list[list[int]] = [[] for _ in range(size)]
    for p, c in zip(table[:, FIELD["pitch"]].astype(np.int64), seen["chord"], strict=True):
        pitches[int(c)].append(int(p))
    masks = [sum(1 << pc for pc in {q % 12 for q in ps}) for ps in pitches]
    weights = [LOW_WEIGHT if (ps and min(ps) < LOW_PITCH_CUTOFF) else 1.0 for ps in pitches]

    def _rot(m: int, by: int) -> int:
        return ((m << by) | (m >> (12 - by))) & 4095

    close = [_rot(m, 1) | _rot(m, 11) for m in range(4096)]
    near = [_rot(m, 2) | _rot(m, 10) for m in range(4096)]
    bits = [m.bit_count() for m in range(4096)]

    best = np.full(size + 1, np.inf, dtype=np.float64)
    came = np.zeros(size + 1, dtype=np.int64)
    best[0] = 0.0

    for start in range(size):
        held = 0
        blur = 0.0
        base = best[start] + toll[start]
        for k in range(start, min(size, start + LONGEST_CHORDS)):
            if k > start and struck_sec[k] - struck_sec[start] > LONGEST_SECONDS:
                break
            fresh = masks[k]
            blur += weights[k] * (SEMITONE_BLUR * bits[fresh & close[held]] + TONE_BLUR * bits[fresh & near[held]])
            held |= fresh
            if base + blur < best[k + 1]:
                best[k + 1] = base + blur
                came[k + 1] = start

    starts: list[int] = []
    k = size
    while k > 0:
        k = int(came[k])
        starts.append(k)

    def _blur_fn(idx: int, held_mask: int) -> float:
        return weights[idx] * (
            SEMITONE_BLUR * bits[masks[idx] & close[held_mask]]
            + TONE_BLUR * bits[masks[idx] & near[held_mask]]
        )

    out_seen: dict[str, Any] = dict(seen)
    out_seen["masks"] = masks
    out_seen["blur_fn"] = _blur_fn
    return np.array(starts[::-1], dtype=np.int64), out_seen


def compute_dp_pedal(
    table: np.ndarray,
    struck_sec: np.ndarray,
    wish: np.ndarray,
    *,
    amount: float = 1.0,
    written_marks: tuple[tuple[float, float], ...] = (),
    silent_spans: tuple[tuple[float, float], ...] = (),
) -> list[tuple[float, int]]:
    """Compute globally optimized continuous CC64 pedal moves [(time_sec, value_0_127), ...].

    wish: per chord pianist pedal preference in [-1, 1].
    amount: 1.0 as learnt, >1.0 more pedal, <1.0 drier.
    """
    if len(table) == 0 or len(struck_sec) == 0:
        return []
    struck = np.asarray(struck_sec, dtype=np.float64)
    w = np.asarray(wish, dtype=np.float64)
    if len(w) != len(struck):
        raise ValueError(f"wish length ({len(w)}) must match chord count ({len(struck)}).")

    starts, seen = _find_change_points(table, struck, written_marks=written_marks)
    size = len(struck)
    onsets = seen["onsets"]
    ends = np.append(starts[1:], size)

    phrase_id = np.cumsum(seen["phrase"])
    p_sum = np.bincount(phrase_id, weights=w)
    p_cnt = np.maximum(np.bincount(phrase_id), 1)
    of_phrase = (p_sum / p_cnt)[phrase_id]

    level = PEDAL_LEVEL + (1.0 - float(amount))
    w_adj = (1.0 - PIECE_SHARE) * w + PIECE_SHARE * float(w.mean())

    written = np.zeros(size, dtype=bool)
    banned = np.zeros(size, dtype=bool)
    for mask, spans in ((written, written_marks), (banned, silent_spans)):
        for begin_q, end_q in spans:
            mask[(onsets >= begin_q - 1e-3) & (onsets < end_q - 1e-3)] = True

    light = float(w_adj.mean()) < level
    moves: list[tuple[float, int]] = [(0.0, UP_VAL)]
    is_down = False
    blur_fn = seen["blur_fn"]
    masks = seen["masks"]

    for start, end in zip(starts, ends, strict=True):
        s_i, e_i = int(start), int(end)
        want = (
            (1.0 - PHRASE_SHARE) * float(w_adj[s_i:e_i].mean())
            + PHRASE_SHARE * float(of_phrase[s_i:e_i].mean())
            - DRY_STACCATO * float(seen["dry"][s_i:e_i].mean())
            - level
        )
        wanted = bool(written[s_i]) or (want > 0.0 and not bool(banned[s_i]))
        touch = (
            light
            and not wanted
            and want > -TOUCH_MARGIN
            and not bool(banned[s_i])
            and bool(seen["new_bass"][s_i] or seen["downbeat"][s_i] or seen["beat"][s_i])
        )
        now = float(struck[s_i])
        gap = float(struck[min(s_i + 1, size - 1)] - struck[s_i]) if size > 1 else 1.0
        if gap <= 1e-4:
            gap = 1.0

        if is_down:
            if bool(seen["phrase"][s_i]):
                lift_t = max(now - BREATH_LIFT_SEC, moves[-1][0] + 0.01)
            else:
                lift_t = now + min(0.02, gap * 0.1)
            moves.append((lift_t, UP_VAL))

        is_down = wanted
        if touch:
            until = float(struck[e_i]) if e_i < size else (now + 1.0)
            press_t = max(moves[-1][0] + 0.01, now + min(0.03, gap * 0.2))
            rel_t = press_t + min(TOUCH_SECONDS, max(0.08, 0.5 * (until - now)))
            moves.append((press_t, DOWN_VAL))
            moves.append((rel_t, UP_VAL))

        if not is_down:
            continue

        catch_t = max(moves[-1][0] + 0.01, now + min(0.02, gap * 0.1) + min(0.09, gap * 0.4))
        moves.append((catch_t, DOWN_VAL))

        held = masks[s_i]
        blur = 0.0
        seg_dur = (float(struck[e_i]) if e_i < size else (now + 1.0)) - now
        allow_half = (not light) and seg_dur >= HALF_MIN_SEGMENT_SEC
        for k in range(s_i + 1, e_i):
            blur += blur_fn(k, held)
            held |= masks[k]
            if allow_half and blur > MUDDY_BLUR:
                next_gap = float(struck[k + 1] - struck[k]) if (k + 1 < size) else 0.3
                room = min(0.10, max(0.03, next_gap * 0.5))
                half_t = max(moves[-1][0] + 0.01, float(struck[k]))
                moves.append((half_t, HALF_VAL))
                moves.append((half_t + room, DOWN_VAL))
                held = masks[k]
                blur = 0.0

        rest = float(seen["silence"][e_i - 1])
        if rest > REST_SECONDS and e_i < size and not bool(written[e_i - 1]):
            lift_rest = max(moves[-1][0] + 0.01, float(struck[e_i]) - rest)
            moves.append((lift_rest, UP_VAL))
            is_down = False

    moves.append((float(struck[-1]) + 2.5, UP_VAL))
    return moves

"""Score feature extraction for V5 voicing, breath, harmonic waves, pedal, and repetition.

Adapted from microbians/humanizer (MIT License, https://github.com/microbians/humanizer).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import uniform_filter1d

# Columns of the canonical V5 note table
SCORE_FIELDS: tuple[str, ...] = (
    "onset",        # 0: onset in quarter notes
    "duration",     # 1: written duration in quarter notes
    "pitch",        # 2: MIDI pitch (written)
    "staff",        # 3: 1=upper, 2=lower
    "bar_phase",    # 4: position inside measure in [0, 1)
    "is_downbeat",  # 5: 1.0 if measure onset == 0
    "is_beat",      # 6: 1.0 if on integer beat grid
    "dynamic",      # 7: dynamic level relative to mf=0 (-3..+3)
    "has_dynamic",  # 8: 1.0 if an explicit dynamic mark applies
    "hairpin",      # 9: -1 dim, 0 none, +1 cresc
    "accent",       # 10: accent/marcato flag
    "fermata",      # 11: fermata flag
    "is_grace",     # 12: grace note flag
    "staccato",     # 13: staccato/staccatissimo flag
    "tenuto",       # 14: tenuto flag
    "slur_depth",   # 15: 1.0 if inside an active slur
)
FIELD = {name: i for i, name in enumerate(SCORE_FIELDS)}

_DYNAMIC_MAP: dict[str, float] = {
    "ppp": -3.0,
    "pp": -2.0,
    "p": -1.0,
    "mp": -0.35,
    "mf": 0.25,
    "f": 1.2,
    "ff": 2.2,
    "fff": 3.0,
    "fp": -0.6,
    "sfz": 1.6,
    "sf": 1.5,
}

# Krumhansl-Schmuckler major/minor key profiles
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)
PHRASE_BARS: tuple[int, ...] = (2, 4, 8, 16)
KEY_BEATS = 12.0

# Composer sustain pedal habit priors (fraction of time pedal held)
PEDAL_HABITS: dict[str, float] = {
    "bach": 0.17,
    "haydn": 0.17,
    "mozart": 0.30,
    "beethoven": 0.45,
    "liszt": 0.60,
    "schubert": 0.69,
    "chopin": 0.70,
    "schumann": 0.74,
    "satie": 0.82,
    "brahms": 0.95,
    "rachmaninoff": 0.95,
    "debussy": 0.96,
    "ravel": 0.92,
    "scriabin": 0.98,
}

# Composer beat rubato spread priors (log2 beat duration std)
COMPOSER_RUBATO: dict[str, float] = {
    "bach": 0.16,
    "haydn": 0.16,
    "mozart": 0.12,
    "beethoven": 0.20,
    "schubert": 0.22,
    "satie": 0.24,
    "chopin": 0.27,
    "brahms": 0.30,
    "ravel": 0.30,
    "liszt": 0.32,
    "scriabin": 0.32,
    "schumann": 0.34,
    "debussy": 0.34,
    "rachmaninoff": 0.35,
}
DEFAULT_RUBATO = 0.24

# Maximum chord micro asynchrony spread by era/genre (ms)
_SPREAD_CAP_BY_GENRE: dict[str, float] = {
    "baroque": 6.0,
    "classical": 14.0,
    "impressionist": 24.0,
    "romantic": 26.0,
}

# Voicing constants
VOICING_AROUND = 1.0
VOICING_WIDE = 2.0
LINE_REACH = 8.0
ENVELOPE_REACHES: tuple[float, ...] = (0.5, 1.0, 4.0)
SOFTER_LINE = 0.013
SOFTER_CHORDS = 0.007
LINE_DENSITY = 1.3
CHORD_DENSITY = 2.2
PASSAGE_REACH = 4.0
SOFTEST_DELTA = 20.0

# Foot model windows (in chords)
FOOT_AROUND: tuple[int, ...] = (9, 33)
FOOT_HARMONY: tuple[int, ...] = (5, 13)
FOOT_PACE = 101

# Repetition detection constants
MIN_REPEAT_BARS = 2
MAX_REPEAT_BARS = 8
MIN_REPEAT_NOTES = 6
MAX_REPEAT_TIMES = 6


def habit_of_composer(composer: str | None) -> float | None:
    """Return prior sustain pedal usage fraction for a known composer name."""
    low = (composer or "").lower()
    for name, share in PEDAL_HABITS.items():
        if name in low:
            return share
    return None


def rubato_of_composer(composer: str | None, genre: str | None = None) -> float:
    """Return target beat rubato spread (log2 std) for a composer or era."""
    low = (composer or "").lower()
    for name, spread in COMPOSER_RUBATO.items():
        if name in low:
            return spread
    g = (genre or "").lower()
    if g == "baroque":
        return 0.16
    if g == "classical":
        return 0.18
    if g == "impressionist":
        return 0.28
    if g == "romantic":
        return 0.30
    return DEFAULT_RUBATO


def chord_spread_cap_ms(composer: str | None, genre: str | None = None) -> float:
    """Return upper bound (ms) for learned chord micro asynchrony spread."""
    low = (composer or "").lower()
    if any(k in low for k in ("bach", "scarlatti", "handel")):
        return 6.0
    if any(k in low for k in ("mozart", "haydn")):
        return 14.0
    if any(k in low for k in ("satie", "debussy", "ravel")):
        return 24.0
    if any(k in low for k in ("schumann", "chopin", "brahms", "liszt", "rachmaninoff", "schubert", "scriabin")):
        return 26.0
    return _SPREAD_CAP_BY_GENRE.get((genre or "").lower(), 20.0)


def legato_overlap_ratio(composer: str | None, genre: str | None = None) -> float:
    """Return deterministic finger legato hold multiplier for non staccato notes."""
    low = (composer or "").lower()
    if any(k in low for k in ("bach", "scarlatti", "handel")):
        return 1.00
    if any(k in low for k in ("mozart", "haydn")):
        return 1.12
    if any(k in low for k in ("satie", "debussy", "ravel")):
        return 1.38
    if any(k in low for k in ("rachmaninoff", "chopin", "schumann", "liszt", "brahms", "schubert", "scriabin", "beethoven")):
        return 1.42
    g = (genre or "").lower()
    if g == "baroque":
        return 1.00
    if g == "classical":
        return 1.12
    if g == "impressionist":
        return 1.38
    if g == "romantic":
        return 1.42
    return 1.22


def chord_index(onsets: np.ndarray, tol: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Group nearly simultaneous note onsets into chord indices."""
    if len(onsets) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64)
    arr = np.asarray(onsets, dtype=np.float64)
    breaks = np.concatenate([[True], np.diff(arr) > tol])
    chord_ids = np.cumsum(breaks) - 1
    unique_onsets = arr[breaks]
    return unique_onsets, chord_ids


def extract_score_table(
    score: Any,
    part_index: int = 0,
) -> tuple[np.ndarray, list[str], list[float], np.ndarray]:
    """Build canonical (N, 16) note table from a sheet2midi ScoreIR.

    Returns (table, note_ids, measure_numbers, quarters_per_measure).
    """
    from sheet2midi.realize.timeline import build_play_notes, unroll_part_measures

    part = score.parts[part_index]
    unrolled = unroll_part_measures(part.measures)
    play_notes, _slur_spans = build_play_notes(part, unrolled)
    if not play_notes:
        return np.zeros((0, len(SCORE_FIELDS)), dtype=np.float32), [], [], np.zeros(0, dtype=np.float64)

    # Index measure spans and metadata
    m_meta: dict[int, tuple[float, float, float]] = {}
    for um in unrolled:
        ts = um.time_signature
        m_len = float(um.length_quarters)
        beat_q = float(4.0 / ts.denominator)
        if ts.numerator in (6, 9, 12) and ts.denominator == 8:
            beat_q = 1.5
        m_meta[um.measure.number] = (float(um.global_start), max(0.25, m_len), max(0.25, beat_q))

    # Build dynamic marks on global quarter timeline
    dyn_events: list[tuple[float, float]] = []
    for dm in part.dynamics:
        if dm.measure in m_meta:
            g0, _, _ = m_meta[dm.measure]
            level = _DYNAMIC_MAP.get(dm.mark.lower().strip(), 0.0)
            dyn_events.append((g0 + float(dm.onset), level))
    dyn_events.sort(key=lambda pair: pair[0])
    dyn_times = np.array([e[0] for e in dyn_events], dtype=np.float64) if dyn_events else np.zeros(0, dtype=np.float64)
    dyn_vals = np.array([e[1] for e in dyn_events], dtype=np.float64) if dyn_events else np.zeros(0, dtype=np.float64)

    hairpin_spans: list[tuple[float, float, float]] = []
    for hp in part.hairpins:
        if hp.start_measure in m_meta and hp.end_measure in m_meta:
            s_q = m_meta[hp.start_measure][0] + float(hp.start_onset)
            e_q = m_meta[hp.end_measure][0] + float(hp.end_onset)
            if e_q >= s_q:
                hairpin_spans.append((s_q, e_q, 1.0 if hp.kind == "cresc" else -1.0))

    ordered = sorted(play_notes, key=lambda n: (float(n.onset), int(n.pitch.midi), int(n.staff)))
    table = np.zeros((len(ordered), len(SCORE_FIELDS)), dtype=np.float32)
    ids: list[str] = []
    m_nums: list[float] = []
    q_per_m = np.zeros(len(ordered), dtype=np.float64)

    for i, pn in enumerate(ordered):
        onset = float(pn.onset)
        dur = max(1e-3, float(pn.duration))
        g0, m_len, beat_q = m_meta.get(pn.measure_number, (0.0, 4.0, 1.0))
        rel = max(0.0, onset - g0)
        bar_phase = (rel / m_len) % 1.0
        beat_pos = rel / beat_q
        is_downbeat = 1.0 if rel < 1e-2 else 0.0
        is_beat = 1.0 if abs(beat_pos - round(beat_pos)) < 0.04 else 0.0

        has_dyn = 0.0
        dyn_lvl = 0.25
        if len(dyn_times) > 0:
            idx = int(np.searchsorted(dyn_times, onset + 1e-3, side="right")) - 1
            if idx >= 0:
                has_dyn = 1.0
                dyn_lvl = float(dyn_vals[idx])

        hp_val = 0.0
        for s_q, e_q, sign in hairpin_spans:
            if s_q - 1e-3 <= onset <= e_q + 1e-3:
                hp_val += sign

        arts = {a.lower() for a in pn.articulations}
        orns = {o.lower() for o in pn.ornaments}
        table[i] = (
            onset,
            dur,
            float(pn.pitch.midi),
            float(pn.staff),
            bar_phase,
            is_downbeat,
            is_beat,
            dyn_lvl,
            has_dyn,
            float(np.clip(hp_val, -1.0, 1.0)),
            1.0 if ("accent" in arts or "marcato" in arts) else 0.0,
            1.0 if "fermata" in orns else 0.0,
            1.0 if pn.graces else 0.0,
            1.0 if ("staccato" in arts or "staccatissimo" in arts) else 0.0,
            1.0 if "tenuto" in arts else 0.0,
            1.0 if (pn.slurred_from_prev or pn.slurred_to_next) else 0.0,
        )
        ids.append(pn.id)
        m_nums.append(float(pn.measure_number))
        q_per_m[i] = m_len

    return table, ids, m_nums, q_per_m


def _smooth_2d(values: np.ndarray, width: float) -> np.ndarray:
    """Gaussian smooth (T, C) array along axis 0."""
    if len(values) == 0:
        return values.copy()
    reach = max(1, int(np.ceil(width * 3.0)))
    xs = np.arange(-reach, reach + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (xs / max(1e-3, width)) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values.astype(np.float64), ((reach, reach), (0, 0)), mode="edge")
    cols = [np.convolve(padded[:, c], kernel, mode="valid") for c in range(values.shape[1])]
    return np.stack(cols, axis=1)


def harmony_features(chroma: np.ndarray, bass: np.ndarray) -> np.ndarray:
    """Compute 28 Krumhansl key relative harmonic and multi scale change features per beat."""
    if len(chroma) == 0:
        return np.zeros((0, 28), dtype=np.float32)
    profiles = np.stack([np.roll(shape, k) for shape in (MAJOR_PROFILE, MINOR_PROFILE) for k in range(12)], axis=0)
    profiles = (profiles - profiles.mean(axis=1, keepdims=True)) / (profiles.std(axis=1, keepdims=True) + 1e-6)
    around = _smooth_2d(chroma, KEY_BEATS)
    around_z = (around - around.mean(axis=1, keepdims=True)) / (around.std(axis=1, keepdims=True) + 1e-6)
    key = (around_z @ profiles.T).argmax(axis=1)
    turn = (np.arange(12)[None, :] + (key % 12)[:, None]) % 12
    share = chroma / np.maximum(chroma.sum(axis=1, keepdims=True), 1e-6)
    bass_rel = np.take_along_axis(bass, turn, axis=1)
    chroma_rel = np.take_along_axis(share, turn, axis=1)
    is_minor = (key >= 12).astype(np.float64)[:, None]

    changes: list[np.ndarray] = []
    for reach in (2, 8, 16):
        padded = np.pad(share, ((reach + 1, reach), (0, 0)), mode="edge")
        cs = np.cumsum(padded, axis=0)
        here = np.arange(len(share)) + reach
        before = cs[here] - cs[here - reach]
        after = cs[here + reach] - cs[here]
        dot = (before * after).sum(axis=1)
        denom = np.maximum(np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1), 1e-6)
        changes.append(1.0 - dot / denom)
    return np.concatenate([chroma_rel, bass_rel, is_minor, np.stack(changes, axis=1)], axis=1).astype(np.float32)


def bar_phrase_phase(bar_positions: np.ndarray) -> np.ndarray:
    """Compute 8 cyclic sin/cos coordinates over 2, 4, 8, and 16 bar phrase spans."""
    if len(bar_positions) == 0:
        return np.zeros((0, 8), dtype=np.float32)
    cols: list[np.ndarray] = []
    for n_bars in PHRASE_BARS:
        ang = 2.0 * np.pi * bar_positions / float(n_bars)
        cols.append(np.sin(ang))
        cols.append(np.cos(ang))
    return np.stack(cols, axis=1).astype(np.float32)


def beat_feature_matrix(table: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate note table to one row per beat with harmony and 2/4/8/16 bar phrase phase.

    Returns (beat_features (B, F), note_beat_index (N,)).
    """
    if len(table) == 0:
        return np.zeros((0, 48), dtype=np.float32), np.zeros(0, dtype=np.int64)
    onsets = table[:, FIELD["onset"]].astype(np.float64)
    beat_idx = np.floor(onsets - onsets[0] + 1e-3).astype(np.int64)
    size = int(beat_idx[-1]) + 1
    counts = np.bincount(beat_idx, minlength=size).astype(np.float64)
    safe_counts = np.maximum(counts, 1.0)

    pitch = table[:, FIELD["pitch"]].astype(np.float64)
    dur = table[:, FIELD["duration"]].astype(np.float64)
    dyn = table[:, FIELD["dynamic"]].astype(np.float64)
    hp = table[:, FIELD["hairpin"]].astype(np.float64)
    accent = table[:, FIELD["accent"]].astype(np.float64)
    fermata = table[:, FIELD["fermata"]].astype(np.float64)
    slur = table[:, FIELD["slur_depth"]].astype(np.float64)
    stac = table[:, FIELD["staccato"]].astype(np.float64)

    mean_pitch = np.bincount(beat_idx, pitch, minlength=size) / safe_counts
    peak_pitch = np.full(size, -np.inf, dtype=np.float64)
    floor_pitch = np.full(size, np.inf, dtype=np.float64)
    np.maximum.at(peak_pitch, beat_idx, pitch)
    np.minimum.at(floor_pitch, beat_idx, pitch)
    silent = counts == 0
    peak_pitch[silent] = 60.0
    floor_pitch[silent] = 60.0
    mean_pitch[silent] = 60.0

    density = np.log1p(counts)
    mean_dur = np.bincount(beat_idx, dur, minlength=size) / safe_counts
    mean_dyn = np.bincount(beat_idx, dyn, minlength=size) / safe_counts
    mean_hp = np.bincount(beat_idx, hp, minlength=size) / safe_counts
    max_acc = np.zeros(size, dtype=np.float64)
    max_ferm = np.zeros(size, dtype=np.float64)
    np.maximum.at(max_acc, beat_idx, accent)
    np.maximum.at(max_ferm, beat_idx, fermata)
    mean_slur = np.bincount(beat_idx, slur, minlength=size) / safe_counts
    mean_stac = np.bincount(beat_idx, stac, minlength=size) / safe_counts

    # Pitch-class chroma and bass chroma weighted by written duration
    chroma = np.zeros((size, 12), dtype=np.float64)
    bass_chroma = np.zeros((size, 12), dtype=np.float64)
    pcs = np.mod(np.round(pitch).astype(np.int64), 12)
    np.add.at(chroma, (beat_idx, pcs), np.clip(dur, 0.1, 4.0))
    lowest_mask = pitch <= (floor_pitch[beat_idx] + 2.0)
    np.add.at(bass_chroma, (beat_idx[lowest_mask], pcs[lowest_mask]), 1.0)

    # Bar position curve from downbeat resets
    phase = table[:, FIELD["bar_phase"]].astype(np.float64)
    slot_phase = np.bincount(beat_idx, phase, minlength=size) / safe_counts
    is_db = np.zeros(size, dtype=np.float64)
    np.maximum.at(is_db, beat_idx, table[:, FIELD["is_downbeat"]].astype(np.float64))
    bar_idx = np.cumsum(is_db > 0.5)
    bar_pos = bar_idx + np.clip(slot_phase, 0.0, 0.999)

    harm = harmony_features(chroma, bass_chroma)
    phrase = bar_phrase_phase(bar_pos)

    # Local forward/backward contour deltas
    peak_norm = (peak_pitch - 60.0) / 24.0
    pitch_grad_fwd = np.diff(peak_norm, append=peak_norm[-1])
    pitch_grad_bwd = np.diff(peak_norm, prepend=peak_norm[0])
    base = np.stack(
        [
            (mean_pitch - 60.0) / 24.0,
            peak_norm,
            (floor_pitch - 60.0) / 24.0,
            pitch_grad_fwd,
            pitch_grad_bwd,
            density,
            np.log2(np.maximum(mean_dur, 0.05)),
            mean_dyn,
            mean_hp,
            max_acc,
            max_ferm,
            mean_slur,
        ],
        axis=1,
    ).astype(np.float32)
    feats = np.concatenate([base, harm, phrase], axis=1).astype(np.float32)
    # 12 + 28 + 8 = 48 channels per beat
    _ = mean_stac
    return feats, beat_idx


def _neighbours(onsets: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.searchsorted(onsets, onsets - reach - 1e-3, side="left"),
        np.searchsorted(onsets, onsets + reach + 1e-3, side="right"),
    )


def over_neighbours(table: np.ndarray, values: np.ndarray, reach: float = VOICING_AROUND) -> np.ndarray:
    """Measure each note's value relative to the mean of notes within reach quarters."""
    onsets = table[:, FIELD["onset"]].astype(np.float64)
    start, end = _neighbours(onsets, reach)
    cs = np.insert(np.cumsum(values.astype(np.float64)), 0, 0.0)
    means = (cs[end] - cs[start]) / np.maximum(end - start, 1)
    return values.astype(np.float64) - means


def _until_passed(onset: np.ndarray, pitch: np.ndarray, strictly: bool) -> tuple[np.ndarray, np.ndarray]:
    """Monotonic stack tracking quarters until pitch moves above/below each note."""
    wait = np.full(len(pitch), LINE_REACH, dtype=np.float64)
    step = np.zeros(len(pitch), dtype=np.float64)
    stack: list[int] = []
    for k in range(len(pitch)):
        while stack and onset[k] > onset[stack[-1]] + 1e-3 and (
            pitch[k] > pitch[stack[-1]] if strictly else pitch[k] >= pitch[stack[-1]]
        ):
            j = stack.pop()
            wait[j] = min(onset[k] - onset[j], LINE_REACH)
            step[j] = pitch[k] - pitch[j]
        stack.append(k)
    return wait, step


def voicing_features(table: np.ndarray) -> np.ndarray:
    """Compute polyphonic melody vs accompaniment features (44 columns per note)."""
    n = len(table)
    if n == 0:
        return np.zeros((0, 44), dtype=np.float32)

    onset = table[:, FIELD["onset"]].astype(np.float64)
    dur = table[:, FIELD["duration"]].astype(np.float64)
    pitch = table[:, FIELD["pitch"]].astype(np.float64)
    staff = table[:, FIELD["staff"]].astype(np.float64)

    # 1. Monotonic contour tracking (14 cols)
    line_cols: list[np.ndarray] = []
    for side in (1.0, -1.0):
        after, up = _until_passed(onset, side * pitch, True)
        before, down = _until_passed(-onset[::-1], side * pitch[::-1], True)
        same_after, _ = _until_passed(onset, side * pitch, False)
        same_before, _ = _until_passed(-onset[::-1], side * pitch[::-1], False)
        b_rev = before[::-1]
        d_rev = down[::-1]
        sb_rev = same_before[::-1]
        line_cols.extend(
            [
                np.log2(np.maximum(after, 0.0) + 0.05),
                np.log2(np.maximum(b_rev, 0.0) + 0.05),
                np.log2(np.maximum(np.minimum(after, b_rev), 0.0) + 0.05),
                up,
                d_rev,
                np.log2(np.maximum(same_after, 0.0) + 0.05),
                np.log2(np.maximum(sb_rev, 0.0) + 0.05),
            ]
        )

    # 2. Multi-scale pitch envelope (9 cols)
    for reach in ENVELOPE_REACHES:
        start, end = _neighbours(onset, reach)
        max_p = np.array([pitch[a:b].max() for a, b in zip(start, end, strict=True)], dtype=np.float64)
        min_p = np.array([pitch[a:b].min() for a, b in zip(start, end, strict=True)], dtype=np.float64)
        line_cols.extend([max_p - pitch, pitch - min_p, (end - start) / reach])

    # 3. Per-hand melodic steps and gaps (8 cols)
    steps = np.zeros((n, 8), dtype=np.float64)
    for hand in np.unique(staff):
        mine = np.flatnonzero(staff == hand)
        idx_arr = np.arange(len(mine))
        for col, offset in enumerate((1, 2, 3, -1, -2, -3)):
            nbr = mine[np.clip(idx_arr + offset, 0, len(mine) - 1)]
            steps[mine, col] = pitch[nbr] - pitch[mine]
        steps[mine, 6] = np.diff(onset[mine], append=onset[mine][-1] + 1.0)
        steps[mine, 7] = np.diff(onset[mine], prepend=onset[mine][0] - 1.0)

    # 4. Chord rank, duration, and notation context (13 cols)
    _, chord = chord_index(onset)
    n_chords = int(chord[-1]) + 1
    c_high = np.full(n_chords, -np.inf, dtype=np.float64)
    c_low = np.full(n_chords, np.inf, dtype=np.float64)
    np.maximum.at(c_high, chord, pitch)
    np.minimum.at(c_low, chord, pitch)
    c_size = np.bincount(chord).astype(np.float64)
    c_span = np.maximum(c_high - c_low, 1.0)

    top_dist = c_high[chord] - pitch
    bot_dist = pitch - c_low[chord]
    rel_pos = (pitch - c_low[chord]) / c_span[chord]
    is_top = (pitch >= c_high[chord] - 0.1).astype(np.float64)
    is_bot = (pitch <= c_low[chord] + 0.1).astype(np.float64)

    w_start, w_end = _neighbours(onset, VOICING_WIDE)
    w_cs_dur = np.insert(np.cumsum(dur), 0, 0.0)
    w_mean_dur = (w_cs_dur[w_end] - w_cs_dur[w_start]) / np.maximum(w_end - w_start, 1)
    dur_ratio = np.log2(np.maximum(dur, 0.02) / np.maximum(w_mean_dur, 0.02))

    ctx = np.stack(
        [
            top_dist,
            bot_dist,
            rel_pos,
            is_top,
            is_bot,
            np.log1p(c_size[chord]),
            np.log2(np.maximum(dur, 0.02)),
            dur_ratio,
            (pitch - 60.0) / 24.0,
            staff - 1.5,
            table[:, FIELD["is_downbeat"]].astype(np.float64),
            table[:, FIELD["accent"]].astype(np.float64),
            table[:, FIELD["dynamic"]].astype(np.float64),
        ],
        axis=1,
    )

    return np.concatenate([np.stack(line_cols, axis=1), steps, ctx], axis=1).astype(np.float32)


def voicing_contrast_scale(table: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    """Widen melody vs accompaniment separation gently inside soft passages."""
    if len(table) == 0:
        return np.zeros(0, dtype=np.float64)
    onset = table[:, FIELD["onset"]].astype(np.float64)
    start, end = _neighbours(onset, PASSAGE_REACH)
    _, chord = chord_index(onset)
    c_size = np.bincount(chord)[chord].astype(np.float64)

    def _win_mean(vals: np.ndarray) -> np.ndarray:
        cs = np.insert(np.cumsum(vals.astype(np.float64)), 0, 0.0)
        return (cs[end] - cs[start]) / np.maximum(end - start, 1)

    line_amt = np.clip((CHORD_DENSITY - _win_mean(c_size)) / (CHORD_DENSITY - LINE_DENSITY), 0.0, 1.0)
    vel_mean = float(np.mean(velocity))
    under = np.clip(vel_mean - _win_mean(velocity), -SOFTEST_DELTA, SOFTEST_DELTA)
    return np.exp((SOFTER_CHORDS + (SOFTER_LINE - SOFTER_CHORDS) * line_amt) * under)


def foot_features(table: np.ndarray, composer: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Build per chord feature matrix for learned sustain pedal prediction.

    Returns (chord_features (C, F), chord_ids (N,)).
    """
    n = len(table)
    if n == 0:
        return np.zeros((0, 62), dtype=np.float32), np.zeros(0, dtype=np.int64)
    onset = table[:, FIELD["onset"]].astype(np.float64)
    _, chord = chord_index(onset)
    first = np.flatnonzero(np.concatenate([[True], np.diff(chord) > 0]))
    c_count = len(first)
    c_size = np.diff(np.append(first, n)).astype(np.float64)

    pitch = table[:, FIELD["pitch"]].astype(np.float64)
    dur = table[:, FIELD["duration"]].astype(np.float64)
    pcs = np.mod(np.round(pitch).astype(np.int64), 12)
    chroma = np.zeros((c_count, 12), dtype=np.float64)
    np.add.at(chroma, (chord, pcs), 1.0)
    chroma = chroma / np.maximum(chroma.max(axis=1, keepdims=True), 1.0)

    c_high = np.full(c_count, -np.inf, dtype=np.float64)
    c_low = np.full(c_count, np.inf, dtype=np.float64)
    np.maximum.at(c_high, chord, pitch)
    np.minimum.at(c_low, chord, pitch)
    c_dur = np.add.reduceat(dur, first) / c_size
    c_gap = np.diff(onset[first], append=onset[first[-1]] + max(0.5, float(c_dur[-1])))
    c_dyn = np.add.reduceat(table[:, FIELD["dynamic"]].astype(np.float64), first) / c_size
    c_stac = np.add.reduceat(table[:, FIELD["staccato"]].astype(np.float64), first) / c_size
    c_slur = np.add.reduceat(table[:, FIELD["slur_depth"]].astype(np.float64), first) / c_size
    c_db = np.maximum.reduceat(table[:, FIELD["is_downbeat"]].astype(np.float64), first)
    c_ferm = np.maximum.reduceat(table[:, FIELD["fermata"]].astype(np.float64), first)

    own = np.stack(
        [
            (c_low - 60.0) / 24.0,
            (c_high - 60.0) / 24.0,
            (c_high - c_low) / 24.0,
            np.log1p(c_size),
            np.log2(np.maximum(c_dur, 0.04)),
            np.log2(np.maximum(c_gap, 0.04)),
            c_dyn,
            c_stac,
            c_slur,
            c_db,
            c_ferm,
        ],
        axis=1,
    )
    win_parts = [own]
    for reach in FOOT_AROUND:
        win_parts.append(uniform_filter1d(own, reach, axis=0, mode="nearest"))
    for reach in FOOT_HARMONY:
        win_parts.append(uniform_filter1d(chroma, reach, axis=0, mode="nearest"))
    pace_win = uniform_filter1d(np.log2(np.maximum(c_gap, 0.04)), FOOT_PACE, mode="nearest")[:, None]
    habit = habit_of_composer(composer)
    habit_col = np.full((c_count, 1), np.nan if habit is None else habit, dtype=np.float64)
    # 11 + 11*2 + 12*2 + 1 + 1 = 59 features
    feats = np.concatenate([*win_parts, pace_win, habit_col], axis=1).astype(np.float32)
    return feats, chord


def _phrase_descriptor(table: np.ndarray, begin_q: float, end_q: float) -> np.ndarray:
    mask = (table[:, FIELD["onset"]] >= begin_q - 1e-3) & (table[:, FIELD["onset"]] < end_q - 1e-3)
    part = table[mask]
    if len(part) == 0:
        return np.zeros(9, dtype=np.float64)
    beats = max(end_q - begin_q, 1e-3)
    pitch = part[:, FIELD["pitch"]].astype(np.float64)
    onset = part[:, FIELD["onset"]].astype(np.float64)
    slope = float(np.polyfit(onset - begin_q, pitch, 1)[0] * beats) if np.ptp(onset) > 0.05 else 0.0
    return np.array(
        [
            float(pitch.mean()),
            float(pitch.max()),
            float(pitch.min()),
            float(np.log2(len(part) / beats)),
            float(part[:, FIELD["dynamic"]].mean()),
            float(part[:, FIELD["hairpin"]].mean()),
            float(part[:, FIELD["accent"]].mean()),
            float(part[:, FIELD["staccato"]].mean()),
            slope,
        ],
        dtype=np.float64,
    )


def find_repeated_phrases(
    table: np.ndarray,
    measure_numbers: list[float],
    quarters_per_measure: np.ndarray,
) -> list[tuple[np.ndarray, float, np.ndarray]]:
    """Detect exact or transposed repeated multi bar phrases.

    Returns list of (start_onsets_q, phrase_length_q, semitone_transpositions).
    """
    if len(table) < MIN_REPEAT_NOTES * 2 or len(measure_numbers) != len(table):
        return []
    m_arr = np.asarray(measure_numbers, dtype=np.int64)
    uniq_m = np.unique(m_arr)
    if len(uniq_m) < MIN_REPEAT_BARS * 2:
        return []

    bar_len = float(np.median(quarters_per_measure)) if len(quarters_per_measure) else 4.0
    bar_len = max(1.0, bar_len)
    onset = table[:, FIELD["onset"]].astype(np.float64)
    pitch = np.round(table[:, FIELD["pitch"]]).astype(np.int64)
    total_bars = int(np.ceil((onset[-1] + 0.5) / bar_len))
    if total_bars < MIN_REPEAT_BARS * 2:
        return []

    def _sig(b_start: int, n_bars: int) -> tuple[tuple[int, int], ...] | None:
        q0 = b_start * bar_len
        q1 = (b_start + n_bars) * bar_len
        idx = np.flatnonzero((onset >= q0 - 1e-2) & (onset < q1 - 1e-2))
        if len(idx) < MIN_REPEAT_NOTES:
            return None
        # Quantize top/melody notes into 8th-note steps to match exact or transposed contours
        rel_steps = np.round((onset[idx] - q0) * 2.0).astype(np.int64)
        base_p = int(pitch[idx[0]])
        return tuple(zip(rel_steps.tolist(), (pitch[idx] - base_p).tolist(), strict=True))

    taken = np.zeros(total_bars + 2, dtype=bool)
    chains: list[tuple[np.ndarray, float, np.ndarray]] = []
    for n_bars in (4, 2):
        sig_map: dict[tuple[tuple[int, int], ...], list[tuple[int, int]]] = {}
        for b in range(total_bars - n_bars + 1):
            sig = _sig(b, n_bars)
            if sig is None:
                continue
            q0 = b * bar_len
            idx0 = int(np.searchsorted(onset, q0 - 1e-2))
            base_p = int(pitch[min(idx0, len(pitch) - 1)])
            sig_map.setdefault(sig, []).append((b, base_p))

        for hits in sig_map.values():
            if len(hits) < 2:
                continue
            filtered: list[tuple[int, int]] = []
            for b, bp in hits:
                if (not filtered or b >= filtered[-1][0] + n_bars) and not taken[b : b + n_bars].any():
                    filtered.append((b, bp))
            if 2 <= len(filtered) <= MAX_REPEAT_TIMES:
                for b, _ in filtered:
                    taken[b : b + n_bars] = True
                starts_q = np.array([b * bar_len for b, _ in filtered], dtype=np.float64)
                shifts = np.array([bp - filtered[0][1] for _, bp in filtered], dtype=np.float64)
                chains.append((starts_q, n_bars * bar_len, shifts))

    chains.sort(key=lambda item: float(item[0][0]))
    return chains


def repetition_features(
    table: np.ndarray,
    starts_q: np.ndarray,
    length_q: float,
    shifts: np.ndarray,
) -> np.ndarray:
    """Build feature rows comparing each repeat occurrence against the preceding statement."""
    rows: list[np.ndarray] = []
    total_q = max(float(table[-1, FIELD["onset"]]) + float(table[-1, FIELD["duration"]]), 1.0)
    descs = [_phrase_descriptor(table, float(s), float(s) + length_q) for s in starts_q]
    for k in range(1, len(starts_q)):
        gap_bars = (float(starts_q[k]) - float(starts_q[k - 1])) / max(1.0, length_q)
        pos_frac = float(starts_q[k]) / total_q
        delta_shift = float(shifts[k] - shifts[k - 1])
        is_last = 1.0 if k == len(starts_q) - 1 else 0.0
        rows.append(
            np.concatenate(
                [
                    descs[k - 1],
                    descs[k] - descs[k - 1],
                    np.array([float(k), float(len(starts_q)), gap_bars, pos_frac, delta_shift, is_last, length_q]),
                ]
            )
        )
    if not rows:
        return np.zeros((0, 25), dtype=np.float32)
    return np.stack(rows, axis=0).astype(np.float32)

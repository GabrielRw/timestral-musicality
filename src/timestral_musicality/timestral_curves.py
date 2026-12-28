"""Optional Timestral 5M expressive MIDI curve generator conditioned on rich score covariates."""

from __future__ import annotations

import inspect
import math
import random
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from .dynamics import DynamicCurvePlanner
from .timeline import PlayNote

TIMESTRAL_MODEL_ALIASES: dict[str, str] = {
    "timestral-5m": "mistralai/Timestral-5M",
    "timestral-28m": "mistralai/Timestral-28M",
    "timestral-123m": "mistralai/Timestral-123M",
    "timestral-209m": "mistralai/Timestral-209M",
}
DEFAULT_TIMESTRAL_MODEL = "mistralai/Timestral-5M"

TARGET_CHANNEL_NAMES: tuple[str, ...] = (
    "log_ioi_ratio",
    "onset_micro_offset",
    "velocity_residual",
    "articulation_ratio",
    "cc11_envelope_residual",
)

CHANNEL_SCALES: tuple[float, ...] = (0.16, 0.05, 1.0, 0.25, 1.0)
CHANNEL_BOUNDS: tuple[tuple[float, float], ...] = (
    (-0.16, 0.16),
    (-0.05, 0.05),
    (-1.0, 1.0),
    (-0.25, 0.25),
    (-1.0, 1.0),
)

V2_TARGET_CHANNEL_NAMES: tuple[str, ...] = (
    "log_ioi_ratio",
    "onset_micro_offset",
    "velocity_residual",
    "articulation_ratio",
    "accomp_velocity_residual",
    "hand_asynchrony",
    "cc64_pedal_depth",
)
V2_CHANNEL_SCALES: tuple[float, ...] = (0.18, 0.05, 1.0, 0.25, 1.0, 0.04, 0.50)
V2_CHANNEL_BOUNDS: tuple[tuple[float, float], ...] = (
    (-0.24, 0.24),
    (-0.06, 0.06),
    (-1.5, 1.5),
    (-0.30, 0.30),
    (-1.5, 1.5),
    (-0.08, 0.08),
    (0.0, 1.0),
)
DEFAULT_STYLE_PROFILE: tuple[float, float, float, float] = (1.0, 1.0, 0.7, 0.65)

CONTINUOUS_COVARIATE_NAMES: tuple[str, ...] = (
    "pitch_norm",
    "interval_in",
    "interval_out",
    "note_density",
    "phrase_pos",
    "dist_to_phrase_end",
    "slur_arch",
    "metrical_weight",
    "target_dyn_norm",
    "dyn_slope",
    "harmonic_tension",
    "beat_sin",
    "beat_cos",
    "tempo_norm",
)

CATEGORICAL_COVARIATE_NAMES: tuple[str, ...] = (
    "articulation_id",
    "ornament_id",
    "instrument_family_id",
    "style_id",
)

_ARTICULATION_CODES: dict[str, int] = {
    "": 0,
    "staccato": 1,
    "staccatissimo": 2,
    "tenuto": 3,
    "accent": 4,
    "marcato": 5,
    "portato": 6,
}

_ORNAMENT_CODES: dict[str, int] = {
    "": 0,
    "trill": 1,
    "turn": 2,
    "inverted_turn": 2,
    "mordent": 3,
    "inverted_mordent": 3,
    "fermata": 4,
    "arpeggio": 5,
}

_INSTRUMENT_FAMILY_CODES: dict[str, int] = {
    "piano": 1,
    "guitar": 1,
    "trumpet_bb": 2,
    "trumpet_c": 2,
    "horn_f": 2,
    "trombone": 2,
    "flute": 3,
    "oboe": 3,
    "clarinet_bb": 3,
    "violin": 4,
    "viola": 4,
    "cello": 4,
    "choir": 5,
}

# Diatonic circle of fifths tension lookup relative to tonic pitch class (0..11)
_PC_TENSION: tuple[float, ...] = (
    0.0,   # tonic
    0.95,  # b2
    0.35,  # 2
    0.45,  # b3
    0.20,  # 3
    0.40,  # 4
    1.0,   # tritone
    0.15,  # 5
    0.70,  # b6
    0.30,  # 6
    0.65,  # b7
    0.85,  # leading tone
)


def _clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def resolve_timestral_model_id(name: str) -> str:
    """Resolve a short Timestral alias or preserve an existing local checkpoint path."""
    raw = (name or "timestral-5m").strip()
    local_path = Path(raw).expanduser()
    if local_path.exists():
        return str(local_path)
    key = raw.lower()
    return TIMESTRAL_MODEL_ALIASES.get(key, raw)


def load_timestral_forecaster(
    model_id: str = DEFAULT_TIMESTRAL_MODEL,
    device: str = "cpu",
) -> Any:
    """Lazy load TimestralForecaster from the optional timestral package."""
    resolved = resolve_timestral_model_id(model_id)
    try:
        from timestral import TimestralForecaster  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "timestral is not installed. Install with: "
            "pip install 'sheet2midi[timestral]' or "
            "pip install git+https://github.com/mistralai/timestral.git"
        ) from exc
    return TimestralForecaster.from_pretrained(resolved, device=device)


@dataclass
class ExpressiveCurvePlan:
    """Smoothed 5 channel musical residual offsets over a uniform quarter note grid."""

    step_quarters: Fraction
    model_id: str
    strength: float
    quantile: float
    velocity_offsets: list[float]
    cc_offsets: list[float]
    rubato_offsets: list[float]
    log_ioi_ratios: list[float] = field(default_factory=list)
    articulation_scales: list[float] = field(default_factory=list)
    phrase_bounds: list[int] = field(default_factory=list)
    window_count: int = 1
    rubato_scale: float = 1.0
    max_timing_quarters: float = 0.05
    use_tempo_rubato: bool = False
    bloom_strength: float = 0.0
    phrase_breath_quarters: float = 0.0
    quantile_boost: float = 0.0
    accomp_velocity_offsets: list[float] = field(default_factory=list)
    dual_voice_velocity: bool = False
    hand_asynchrony_offsets: list[float] = field(default_factory=list)
    cc64_pedal_curve: list[float] = field(default_factory=list)
    piano_v2: bool = False
    hand_asynchrony_scale: float = 1.0
    _cumulative_rubato_q: list[float] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.log_ioi_ratios:
            self.log_ioi_ratios = [0.0] * len(self.rubato_offsets)
        if not self.articulation_scales:
            self.articulation_scales = [1.0] * len(self.velocity_offsets)
        step_f = float(self.step_quarters)
        cum: list[float] = []
        acc = 0.0
        bound_set = set(self.phrase_bounds)
        for i, ratio in enumerate(self.log_ioi_ratios):
            if i in bound_set:
                acc = 0.0
            else:
                # Gently decay cumulative drift so bars stay anchored around written tempo
                acc = acc * 0.88 + (math.exp(_clamp(ratio, -0.16, 0.16)) - 1.0) * step_f * 0.35
                acc = _clamp(acc, -0.05, 0.05)
            cum.append(acc)
        self._cumulative_rubato_q = cum

    def _interp(self, values: list[float], q: Fraction) -> float:
        if not values:
            return 0.0
        pos = max(0.0, float(q) / float(self.step_quarters))
        idx = int(math.floor(pos))
        if idx >= len(values) - 1:
            return values[-1]
        frac = pos - idx
        return values[idx] + (values[idx + 1] - values[idx]) * frac

    def velocity_delta_at(self, q: Fraction) -> int:
        return int(round(self._interp(self.velocity_offsets, q)))

    def accomp_velocity_delta_at(self, q: Fraction) -> int:
        if self.accomp_velocity_offsets:
            return int(round(self._interp(self.accomp_velocity_offsets, q)))
        return self.velocity_delta_at(q)

    def cc_delta_at(self, q: Fraction) -> int:
        return int(round(self._interp(self.cc_offsets, q)))

    def articulation_scale_at(self, q: Fraction) -> float:
        lo, hi = (0.72, 1.18) if self.piano_v2 else (0.75, 1.15)
        return _clamp(self._interp(self.articulation_scales, q), lo, hi)

    def hand_asynchrony_ticks_at(self, q: Fraction, ppq: int) -> int:
        if not self.hand_asynchrony_offsets:
            return 0
        val = _clamp(self._interp(self.hand_asynchrony_offsets, q) * self.hand_asynchrony_scale, -0.08, 0.08)
        return int(round(val * ppq))

    def cc64_value_at(self, q: Fraction) -> int:
        if not self.cc64_pedal_curve:
            return 127
        return max(0, min(127, int(round(_clamp(self._interp(self.cc64_pedal_curve, q), 0.0, 1.0) * 127.0))))

    def tempo_rubato_multipliers(self) -> list[tuple[Fraction, float]]:
        """Convert log_ioi_ratios into smooth zero mean phrase (quarter, bpm_multiplier) points."""
        if not self.log_ioi_ratios:
            return []
        vals = self.log_ioi_ratios
        n = len(vals)
        # Apply a wide Gaussian phrase smoother (radius 4 eighth notes, sigma 2.0) to eliminate beat jitter
        smoothed = _gaussian_smooth_1d(vals, radius=4, sigma=2.0)
        mean_lr = sum(smoothed) / n
        if self.piano_v2:
            lo_m, hi_m = (0.78, 1.22)
        else:
            lo_m, hi_m = (0.88, 1.12) if self.rubato_scale <= 1.35 else (0.82, 1.18)
        out: list[tuple[Fraction, float]] = []
        for i, lr in enumerate(smoothed):
            mult = max(lo_m, min(hi_m, math.exp(-(lr - mean_lr) * self.rubato_scale)))
            out.append((self.step_quarters * i, mult))
        return out

    def timing_tick_delta_at(self, q: Fraction, ppq: int) -> int:
        micro_q = self._interp(self.rubato_offsets, q)
        drift_q = 0.0 if self.use_tempo_rubato else self._interp(self._cumulative_rubato_q, q)
        if self.max_timing_quarters <= 0.05:
            max_ticks = min(48, max(1, ppq // 20))
        else:
            max_ticks = min(int(round(self.max_timing_quarters * ppq)), max(48, ppq // 6))
        return max(-max_ticks, min(max_ticks, int(round((micro_q + drift_q) * ppq))))


def _harmonic_tension(midi: int, fifths: int) -> float:
    tonic_pc = (fifths * 7) % 12
    rel_pc = (midi - tonic_pc) % 12
    return _PC_TENSION[rel_pc]


def derive_phrase_ranges(
    play_notes: list[PlayNote],
    slur_spans: list[tuple[Fraction, Fraction]],
    total_quarters: Fraction,
    step: Fraction = Fraction(1, 2),
) -> list[tuple[Fraction, Fraction]]:
    """Derive phrase ranges from merged slurs, breath marks, or rests >= 0.5 quarters."""
    ordered_notes = sorted(play_notes, key=lambda n: n.onset)
    phrase_ranges: list[tuple[Fraction, Fraction]] = []
    if slur_spans:
        merged_slurs: list[tuple[Fraction, Fraction]] = []
        for s_q, e_q in sorted(slur_spans, key=lambda x: x[0]):
            if merged_slurs and s_q <= merged_slurs[-1][1] + Fraction(1, 8):
                merged_slurs[-1] = (merged_slurs[-1][0], max(merged_slurs[-1][1], e_q))
            else:
                merged_slurs.append((s_q, e_q))
        phrase_ranges.extend(merged_slurs)
    elif ordered_notes:
        p_start = ordered_notes[0].onset
        prev_end = ordered_notes[0].onset + ordered_notes[0].duration
        for n in ordered_notes[1:]:
            if n.onset - prev_end >= Fraction(1, 2):
                phrase_ranges.append((p_start, prev_end))
                p_start = n.onset
            prev_end = max(prev_end, n.onset + n.duration)
            if n.breath_after:
                phrase_ranges.append((p_start, prev_end))
                p_start = prev_end
        phrase_ranges.append((p_start, prev_end))
    if not phrase_ranges:
        phrase_ranges.append((Fraction(0), max(total_quarters, step)))
    return phrase_ranges


def meter_weight_and_phase(
    q: Fraction,
    measure_meters: list[tuple[Fraction, Fraction, int, int]] | None,
    cursor: int = 0,
) -> tuple[float, float, float, int]:
    """Return (metrical_weight, beat_sin, beat_cos, updated_cursor) using real barline meters."""
    if measure_meters:
        idx = max(0, min(len(measure_meters) - 1, cursor))
        while idx + 1 < len(measure_meters) and measure_meters[idx][1] <= q:
            idx += 1
        m_start, m_end, num, den = measure_meters[idx]
        m_len = max(Fraction(1, 4), m_end - m_start)
        rel_q = max(Fraction(0), q - m_start)
        frac = float(rel_q / m_len)
        phase = 2.0 * math.pi * (frac % 1.0)
        # Compound meters (6/8, 9/8, 12/8) accent dotted quarters; simple meters accent beats
        is_compound = den == 8 and num in (6, 9, 12)
        beat_unit_q = Fraction(3, 2) if is_compound else Fraction(4, max(1, den))
        if rel_q == 0:
            mw = 1.0
        elif num in (4, 12) and abs(frac - 0.5) < 1e-4:
            mw = 0.72
        elif (rel_q % beat_unit_q) == 0:
            mw = 0.45
        else:
            mw = 0.0
        return mw, math.sin(phase), math.cos(phase), idx

    beat_mod = q % Fraction(4)
    if beat_mod == 0:
        mw = 1.0
    elif beat_mod == Fraction(2):
        mw = 0.7
    elif q.denominator == 1:
        mw = 0.45
    else:
        mw = 0.0
    phase = 2.0 * math.pi * (float(beat_mod) / 4.0)
    return mw, math.sin(phase), math.cos(phase), 0


def extract_rich_covariates(
    play_notes: list[PlayNote],
    slur_spans: list[tuple[Fraction, Fraction]],
    dyn_planner: DynamicCurvePlanner,
    tempo_source: Any,
    total_quarters: Fraction,
    *,
    instrument: str = "general",
    style_id: int = 0,
    step_quarters: Fraction = Fraction(1, 2),
) -> tuple[list[list[float]], list[list[float]]]:
    """Extract 14 continuous and 4 categorical score covariates on a fixed quarter grid."""
    step = step_quarters if step_quarters > 0 else Fraction(1, 2)
    n_steps = max(4, int(math.ceil(float(total_quarters / step))) + 1)

    ordered_notes = sorted(play_notes, key=lambda n: n.onset)
    # Track the highest pitched voice at each distinct onset so polyphonic chords never sawtooth covariates
    melody_notes: list[PlayNote] = []
    if ordered_notes:
        group: list[PlayNote] = [ordered_notes[0]]
        for n in ordered_notes[1:]:
            if n.onset == group[0].onset:
                group.append(n)
            else:
                melody_notes.append(max(group, key=lambda x: (x.pitch.midi, -x.staff)))
                group = [n]
        melody_notes.append(max(group, key=lambda x: (x.pitch.midi, -x.staff)))

    midis = [float(n.pitch.midi) for n in melody_notes]
    if midis:
        mean_midi = sum(midis) / len(midis)
        var = sum((m - mean_midi) ** 2 for m in midis) / len(midis)
        std_midi = max(6.0, math.sqrt(var))
    else:
        mean_midi = 60.0
        std_midi = 6.0

    phrase_ranges = derive_phrase_ranges(play_notes, slur_spans, total_quarters, step)
    measure_meters = getattr(tempo_source, "measure_meters", None)
    meter_cursor = 0

    fam_code = float(_INSTRUMENT_FAMILY_CODES.get(instrument.strip().lower(), 0))
    style_code = float(max(0, int(style_id)))
    get_bpm = (
        tempo_source.bpm_at
        if hasattr(tempo_source, "bpm_at") and callable(tempo_source.bpm_at)
        else (lambda _q: float(tempo_source))
    )

    pitch_norm: list[float] = []
    interval_in: list[float] = []
    interval_out: list[float] = []
    note_density: list[float] = []
    phrase_pos: list[float] = []
    dist_phrase_end: list[float] = []
    slur_arch: list[float] = []
    metrical_weight: list[float] = []
    target_dyn: list[float] = []
    dyn_slope: list[float] = []
    harm_tension: list[float] = []
    beat_sin: list[float] = []
    beat_cos: list[float] = []
    tempo_norm: list[float] = []

    art_ids: list[float] = []
    orn_ids: list[float] = []
    fam_ids: list[float] = []
    style_ids: list[float] = []

    note_idx = 0
    prev_midi = mean_midi
    prev_dyn_val: float | None = None
    onset_floats = [float(n.onset) for n in ordered_notes]

    for i in range(n_steps):
        q = step * i
        qf = float(q)
        while note_idx + 1 < len(melody_notes) and melody_notes[note_idx + 1].onset <= q:
            prev_midi = float(melody_notes[note_idx].pitch.midi)
            note_idx += 1

        if melody_notes:
            cur_note = melody_notes[note_idx]
            cur_midi = float(cur_note.pitch.midi)
            next_midi = float(melody_notes[note_idx + 1].pitch.midi) if note_idx + 1 < len(melody_notes) else cur_midi
            pitch_norm.append(_clamp((cur_midi - mean_midi) / std_midi, -2.0, 2.0))
            interval_in.append(_clamp((cur_midi - prev_midi) / 12.0, -1.5, 1.5))
            interval_out.append(_clamp((next_midi - cur_midi) / 12.0, -1.5, 1.5))
            harm_tension.append(_harmonic_tension(cur_note.pitch.midi, cur_note.key_fifths))
            art_key = cur_note.articulations[0].lower() if cur_note.articulations else ""
            orn_key = cur_note.ornaments[0].lower() if cur_note.ornaments else ""
            art_ids.append(float(_ARTICULATION_CODES.get(art_key, 0)))
            orn_ids.append(float(_ORNAMENT_CODES.get(orn_key, 0)))
        else:
            pitch_norm.append(0.0)
            interval_in.append(0.0)
            interval_out.append(0.0)
            harm_tension.append(0.0)
            art_ids.append(0.0)
            orn_ids.append(0.0)

        # Local note density in a 2 quarter window centered at q
        cnt = sum(1 for of in onset_floats if qf - 1.0 <= of <= qf + 1.0)
        note_density.append(_clamp(cnt / 8.0, 0.0, 2.0))

        # Phrase position and distance to phrase end
        p_pos_val = 0.5
        d_end_val = 1.0
        for ps, pe in phrase_ranges:
            if ps <= q <= pe and pe > ps:
                p_pos_val = float(q - ps) / float(pe - ps)
                d_end_val = _clamp(float(pe - q) / 8.0, 0.0, 1.0)
                break
        phrase_pos.append(p_pos_val)
        dist_phrase_end.append(d_end_val)

        # Slur arch sine
        arch_val = 0.0
        for s_q, e_q in slur_spans:
            if s_q <= q <= e_q and e_q > s_q:
                pos = float(q - s_q) / float(e_q - s_q)
                arch_val = max(arch_val, math.sin(math.pi * pos))
        slur_arch.append(arch_val)

        # Meter aware weight and beat phase from actual barline time signatures
        mw_val, b_sin, b_cos, meter_cursor = meter_weight_and_phase(q, measure_meters, meter_cursor)
        metrical_weight.append(mw_val)
        beat_sin.append(b_sin)
        beat_cos.append(b_cos)

        dyn_val = _clamp((dyn_planner.level_at(q) - 3.5) / 3.5, -1.0, 1.0)
        target_dyn.append(dyn_val)
        dyn_slope.append(_clamp((dyn_val - (prev_dyn_val if prev_dyn_val is not None else dyn_val)) * 4.0, -1.0, 1.0))
        prev_dyn_val = dyn_val

        bpm = max(30.0, min(260.0, float(get_bpm(q))))
        tempo_norm.append(_clamp((bpm - 100.0) / 60.0, -1.2, 2.0))

        fam_ids.append(fam_code)
        style_ids.append(style_code)

    continuous = [
        pitch_norm,
        interval_in,
        interval_out,
        note_density,
        phrase_pos,
        dist_phrase_end,
        slur_arch,
        metrical_weight,
        target_dyn,
        dyn_slope,
        harm_tension,
        beat_sin,
        beat_cos,
        tempo_norm,
    ]
    categorical = [art_ids, orn_ids, fam_ids, style_ids]
    return continuous, categorical


def extract_v2_covariates(
    play_notes: list[PlayNote],
    slur_spans: list[tuple[Fraction, Fraction]],
    dyn_planner: DynamicCurvePlanner,
    tempo_source: Any,
    total_quarters: Fraction,
    *,
    instrument: str = "piano",
    style_id: int = 1,
    step_quarters: Fraction = Fraction(1, 2),
    style_profile: tuple[float, float, float, float] = DEFAULT_STYLE_PROFILE,
) -> tuple[list[list[float]], list[list[float]]]:
    """Extract 22 continuous and 4 categorical V2 piano covariates on a fixed quarter grid."""
    step = step_quarters if step_quarters > 0 else Fraction(1, 2)
    cov_cont, cov_cat = extract_rich_covariates(
        play_notes,
        slur_spans,
        dyn_planner,
        tempo_source,
        total_quarters,
        instrument=instrument,
        style_id=style_id,
        step_quarters=step,
    )
    n_steps = len(cov_cont[0])
    dist_phrase_end = cov_cont[5]

    ordered_notes = sorted(play_notes, key=lambda n: n.onset)
    melody_notes: list[PlayNote] = []
    if ordered_notes:
        group: list[PlayNote] = [ordered_notes[0]]
        for n in ordered_notes[1:]:
            if n.onset == group[0].onset:
                group.append(n)
            else:
                melody_notes.append(max(group, key=lambda x: (x.pitch.midi, -x.staff)))
                group = [n]
        melody_notes.append(max(group, key=lambda x: (x.pitch.midi, -x.staff)))

    mel_onsets = [float(n.onset) for n in melody_notes]
    mel_midis = [float(n.pitch.midi) for n in melody_notes]
    all_spans = [
        (float(n.onset), float(n.onset + n.duration), int(n.pitch.midi) % 12)
        for n in ordered_notes
        if n.duration > 0
    ]

    if melody_notes:
        min_midi = min(mel_midis)
        max_midi = max(mel_midis)
        pitch_span = max(1.0, max_midi - min_midi)
        global_apex_idx = max(range(len(melody_notes)), key=lambda idx: mel_midis[idx])
    else:
        min_midi = 60.0
        pitch_span = 1.0
        global_apex_idx = -1

    section_pos: list[float] = []
    climax_proximity: list[float] = []
    harmonic_change_rate: list[float] = []
    cadence_weight: list[float] = []

    mel_idx = 0
    for i in range(n_steps):
        qf = float(step * i)
        section_pos.append((qf % 64.0) / 64.0)

        while mel_idx + 1 < len(melody_notes) and mel_onsets[mel_idx + 1] <= qf:
            mel_idx += 1

        if melody_notes:
            win_indices = [k for k, on_f in enumerate(mel_onsets) if qf - 16.0 <= on_f <= qf + 16.0]
            if win_indices:
                apex_k = max(win_indices, key=lambda k: (mel_midis[k], -abs(mel_onsets[k] - qf)))
            else:
                apex_k = global_apex_idx
            cur_apex_dist = abs(qf - mel_onsets[apex_k])
            time_prox = math.exp(-(cur_apex_dist * cur_apex_dist) / (2.0 * 4.0 * 4.0))
            cur_note = melody_notes[mel_idx]
            cur_h = _clamp((mel_midis[mel_idx] - min_midi) / pitch_span, 0.0, 1.0)
            climax_proximity.append(_clamp(0.6 * time_prox + 0.4 * cur_h, 0.0, 1.0))

            tonic_pc = (cur_note.key_fifths * 7) % 12
            rel_pc = (int(cur_note.pitch.midi) - tonic_pc) % 12
            if rel_pc == 0:
                stability = 1.0
            elif rel_pc == 7:
                stability = 0.75
            else:
                stability = 0.25
            dur_norm = _clamp(float(cur_note.duration) / 2.0, 0.0, 1.0)
            end_prox = _clamp(1.0 - dist_phrase_end[i], 0.0, 1.0)
            cadence_weight.append(_clamp((stability + end_prox + dur_norm) / 3.0, 0.0, 1.0))
        else:
            climax_proximity.append(0.0)
            cadence_weight.append(0.0)

        prev_pcs = {pc for on_f, off_f, pc in all_spans if on_f < qf and off_f > qf - 2.0}
        next_pcs = {pc for on_f, off_f, pc in all_spans if on_f < qf + 2.0 and off_f > qf}
        union_pcs = prev_pcs | next_pcs
        if not union_pcs:
            harmonic_change_rate.append(0.0)
        else:
            inter_pcs = prev_pcs & next_pcs
            harmonic_change_rate.append(_clamp(1.0 - (len(inter_pcs) / len(union_pcs)), 0.0, 1.0))

    rubato_depth, dynamic_range, hand_async, pedal_bloom = (float(x) for x in style_profile)
    v2_cont = list(cov_cont) + [
        section_pos,
        climax_proximity,
        harmonic_change_rate,
        cadence_weight,
        [rubato_depth] * n_steps,
        [dynamic_range] * n_steps,
        [hand_async] * n_steps,
        [pedal_bloom] * n_steps,
    ]
    return v2_cont, cov_cat


def extract_score_covariates(
    play_notes: list[PlayNote],
    slur_spans: list[tuple[Fraction, Fraction]],
    dyn_planner: DynamicCurvePlanner,
    total_quarters: Fraction,
    step_quarters: Fraction = Fraction(1, 2),
) -> list[list[float]]:
    """Extract classic 5 normalized score covariate tracks for backward compatibility."""
    continuous, _ = extract_rich_covariates(
        play_notes,
        slur_spans,
        dyn_planner,
        100.0,
        total_quarters,
        step_quarters=step_quarters,
    )
    # (pitch_norm, interval_in, metrical_weight, slur_arch, target_dyn_norm)
    return [continuous[0], continuous[1], continuous[7], continuous[6], continuous[8]]


def build_expressive_seed(covariates: list[list[float]], seed_len: int, style_id: int = 0) -> list[list[float]]:
    """Build a style aware 5 channel warm start residual seed aligned with target channels."""
    total_len = min(len(covariates[0]), max(1, seed_len))
    if len(covariates) >= 14:
        pitch_norm = covariates[0]
        interval_in = covariates[1]
        phrase_pos = covariates[4]
        slur_arch = covariates[6]
        metrical_weight = covariates[7]
        dyn_slope = covariates[9]
        harm_tension = covariates[10]
    else:
        pitch_norm = covariates[0]
        interval_in = covariates[1]
        metrical_weight = covariates[2]
        slur_arch = covariates[3]
        phrase_pos = [0.5] * len(pitch_norm)
        dyn_slope = [0.0] * len(pitch_norm)
        harm_tension = [0.0] * len(pitch_norm)

    s_idx = int(style_id) % 3
    if s_idx == 1:
        # Romantic: wider rubato, lush CC11 arch, legato articulation bias, warmer velocity
        ioi_gain = 1.6
        vel_mw_w = 0.25
        vel_arch_w = 0.40
        vel_bias = 0.08
        art_bias = 0.12
        cc_arch_w = 0.45
        cc_bias = 0.15
    elif s_idx == 2:
        # Baroque: tighter rubato, crisp detached articulation, strong downbeat accents
        ioi_gain = 0.5
        vel_mw_w = 0.45
        vel_arch_w = 0.25
        vel_bias = 0.05
        art_bias = -0.14
        cc_arch_w = 0.30
        cc_bias = 0.0
    else:
        # Classical: balanced baseline phrasing
        ioi_gain = 1.0
        vel_mw_w = 0.25
        vel_arch_w = 0.30
        vel_bias = 0.0
        art_bias = 0.0
        cc_arch_w = 0.35
        cc_bias = 0.0

    log_ioi_seed: list[float] = []
    micro_seed: list[float] = []
    vel_seed: list[float] = []
    art_seed: list[float] = []
    cc_seed: list[float] = []

    for i in range(total_len):
        p_arch = math.sin(math.pi * _clamp(phrase_pos[i], 0.0, 1.0))
        log_ioi_val = _clamp(
            ioi_gain * (0.05 * (0.5 - p_arch) + 0.04 * harm_tension[i] - 0.03 * metrical_weight[i]),
            -0.16,
            0.16,
        )
        micro_val = _clamp(
            0.015 * (0.5 - slur_arch[i]) - 0.012 * metrical_weight[i] + 0.01 * abs(interval_in[i]),
            -0.05,
            0.05,
        )
        vel_val = _clamp(
            0.30 * pitch_norm[i] + vel_mw_w * metrical_weight[i] + vel_arch_w * slur_arch[i] + 0.20 * interval_in[i] + vel_bias,
            -1.0,
            1.0,
        )
        art_val = _clamp(
            0.12 * slur_arch[i] - 0.06 * metrical_weight[i] + art_bias,
            -0.25,
            0.25,
        )
        cc_val = _clamp(
            cc_arch_w * slur_arch[i] + 0.30 * pitch_norm[i] + 0.40 * dyn_slope[i] + 0.15 * harm_tension[i] + cc_bias,
            -1.0,
            1.0,
        )
        log_ioi_seed.append(log_ioi_val)
        micro_seed.append(micro_val)
        vel_seed.append(vel_val)
        art_seed.append(art_val)
        cc_seed.append(cc_val)

    return [log_ioi_seed, micro_seed, vel_seed, art_seed, cc_seed]


def _to_nested_floats(obj: Any) -> Any:
    if hasattr(obj, "detach"):
        obj = obj.detach().cpu()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return obj


def _extract_forecast_array(forecast_obj: Any, quantile: float) -> list[list[float]]:
    """Normalize Timestral forecast outputs into a list of channel float sequences."""
    raw: Any = None
    if hasattr(forecast_obj, "median") and abs(quantile - 0.5) < 1e-6:
        raw = forecast_obj.median
    elif hasattr(forecast_obj, "quantile") and callable(forecast_obj.quantile):
        levels = getattr(forecast_obj, "quantile_levels", None)
        target_q = quantile
        if levels:
            target_q = min(levels, key=lambda lv: abs(float(lv) - quantile))
        raw = forecast_obj.quantile(target_q)
    elif hasattr(forecast_obj, "quantiles"):
        q_arr = _to_nested_floats(forecast_obj.quantiles)
        if isinstance(q_arr, list) and q_arr:
            idx = max(0, min(len(q_arr) - 1, int(round(quantile * (len(q_arr) - 1)))))
            raw = q_arr[idx]
    else:
        raw = forecast_obj

    data = _to_nested_floats(raw)
    if not isinstance(data, list) or not data:
        return []
    if isinstance(data[0], list) and data[0] and isinstance(data[0][0], list):
        data = data[0]
    if not isinstance(data[0], list):
        data = [data]
    return [[float(x) for x in ch] for ch in data]


def _gaussian_smooth_1d(vals: list[float], radius: int, sigma: float) -> list[float]:
    n = len(vals)
    if n < 3 or radius <= 0 or sigma <= 0.0:
        return list(vals)
    denom = 2.0 * sigma * sigma
    out: list[float] = []
    for i in range(n):
        acc = 0.0
        w_sum = 0.0
        for j in range(max(0, i - radius), min(n, i + radius + 1)):
            d = j - i
            w = math.exp(-(d * d) / denom)
            acc += vals[j] * w
            w_sum += w
        out.append(acc / w_sum if w_sum > 0.0 else vals[i])
    return out


def _smooth_series(vals: list[float]) -> list[float]:
    if len(vals) < 3:
        return list(vals)
    out = [vals[0]]
    for i in range(1, len(vals) - 1):
        out.append(0.25 * vals[i - 1] + 0.5 * vals[i] + 0.25 * vals[i + 1])
    out.append(vals[-1])
    return out


def _as_float32_array(nested: list[list[list[float]]]) -> Any:
    try:
        import numpy as np  # type: ignore

        return np.asarray(nested, dtype=np.float32)
    except ImportError:
        return nested


def _normalize_nch(raw_ch: list[list[float]], pred_len: int, n_ch: int) -> list[list[float]]:
    """Normalize forecast channels to shape (n_ch, pred_len), preserving 3 channel legacy mocks."""
    if n_ch == 5 and len(raw_ch) == 3:
        zeros = [0.0] * pred_len
        vel = (raw_ch[0] + zeros)[:pred_len]
        cc = (raw_ch[1] + zeros)[:pred_len]
        micro = (raw_ch[2] + zeros)[:pred_len]
        return [list(zeros), micro, vel, list(zeros), cc]

    out: list[list[float]] = []
    for ch_idx in range(n_ch):
        if ch_idx < len(raw_ch):
            seq = list(raw_ch[ch_idx][:pred_len])
        else:
            seq = [0.0] * pred_len
        if len(seq) < pred_len:
            pad = seq[-1] if seq else 0.0
            seq.extend([pad] * (pred_len - len(seq)))
        out.append(seq)
    return out


def _normalize_5ch(raw_ch: list[list[float]], pred_len: int) -> list[list[float]]:
    """Normalize 3 channel legacy mocks (vel, cc, micro) or full 5 channel outputs."""
    return _normalize_nch(raw_ch, pred_len, 5)


def _forecast_window(
    model: Any,
    sig: inspect.Signature,
    ctx_ch: list[list[float]],
    cov_cont_full: list[list[float]],
    cov_cat_full: list[list[float]],
    pred_len: int,
    quantile: float,
    *,
    return_bounds: bool = False,
    n_ch: int = 5,
    low_q: float = 0.1,
    high_q: float = 0.9,
) -> Any:
    if "known_covariates" in sig.parameters:
        context_payload = _as_float32_array([ctx_ch])
        known_covs = _as_float32_array([cov_cont_full])
        kwargs: dict[str, Any] = {
            "prediction_length": pred_len,
            "known_covariates": known_covs,
        }
        if "categorical_known_covariates" in sig.parameters:
            kwargs["categorical_known_covariates"] = _as_float32_array([cov_cat_full])
        if "symmetric_averaging" in sig.parameters:
            kwargs["symmetric_averaging"] = False
        if "clip_nonnegative" in sig.parameters:
            kwargs["clip_nonnegative"] = False
        fc_obj = model.forecast(context_payload, **kwargs)
    elif "known_future" in sig.parameters:
        ctx_len = len(ctx_ch[0])
        context_channels = ctx_ch + [c[:ctx_len] for c in cov_cont_full]
        context_payload = _as_float32_array([context_channels])
        future_covs = _as_float32_array([[c[ctx_len:ctx_len + pred_len] for c in cov_cont_full]])
        fc_obj = model.forecast(context_payload, prediction_length=pred_len, known_future=future_covs)
    else:
        ctx_len = len(ctx_ch[0])
        context_channels = ctx_ch + [c[:ctx_len] for c in cov_cont_full]
        context_payload = _as_float32_array([context_channels])
        fc_obj = model.forecast(context_payload, prediction_length=pred_len)

    mid = _normalize_nch(_extract_forecast_array(fc_obj, quantile), pred_len, n_ch)
    if not return_bounds:
        return mid
    low = _normalize_nch(_extract_forecast_array(fc_obj, low_q), pred_len, n_ch)
    high = _normalize_nch(_extract_forecast_array(fc_obj, high_q), pred_len, n_ch)
    return mid, low, high


def generate_timestral_curves(
    play_notes: list[PlayNote],
    slur_spans: list[tuple[Fraction, Fraction]],
    dyn_planner: DynamicCurvePlanner,
    total_quarters: Fraction,
    *,
    model_name: str = "timestral-5m",
    strength: float = 0.5,
    quantile: float = 0.5,
    device: str = "cpu",
    step_quarters: Fraction = Fraction(1, 2),
    forecaster: Any = None,
    instrument: str = "general",
    style_id: int = 0,
    tempo_source: Any = 100.0,
    window_context: int = 48,
    window_horizon: int = 24,
    window_stride: int = 12,
    context_anchor: float = 0.65,
    use_phrase_recenter: bool = True,
    temperature: float = 0.0,
    rubato_scale: float = 1.0,
    bloom_strength: float = 0.0,
    phrase_breath_quarters: float = 0.0,
    quantile_boost: float = 0.0,
    init_context: int | None = None,
    seed: int = 42,
    dual_voice_velocity: bool = False,
    piano_v2: bool = False,
    style_profile: tuple[float, float, float, float] | None = None,
    phrase_intensity: float = 0.0,
    hand_asynchrony_scale: float = 1.0,
) -> ExpressiveCurvePlan:
    """Generate bounded 5 or 7 channel expressive curves using rolling phrase windows."""
    model_id = resolve_timestral_model_id(model_name)
    clamped_strength = _clamp(float(strength), 0.0, 1.5)
    clamped_q = _clamp(float(quantile), 0.01, 0.99)
    anchor = _clamp(float(context_anchor), 0.0, 1.0)
    temp = _clamp(float(temperature), 0.0, 1.0)
    rub_scale = _clamp(float(rubato_scale), 0.5, 2.5)
    bloom = _clamp(float(bloom_strength), 0.0, 1.0)
    breath_q = _clamp(float(phrase_breath_quarters), 0.0, 0.35)
    q_boost = _clamp(float(quantile_boost), 0.0, 1.5)
    p_intensity = _clamp(float(phrase_intensity), 0.0, 1.5)
    rng = random.Random(seed)
    n_ch = 7 if piano_v2 else 5
    active_bounds = V2_CHANNEL_BOUNDS if piano_v2 else CHANNEL_BOUNDS
    active_scales = V2_CHANNEL_SCALES if piano_v2 else CHANNEL_SCALES
    ar_rho = (0.72, 0.35, 0.68, 0.40, 0.75, 0.50, 0.0) if piano_v2 else (0.72, 0.35, 0.68, 0.40, 0.75)
    ar_state = [0.0] * n_ch
    max_timing_q = (
        0.06
        if piano_v2
        else (
            0.05
            if (temp == 0.0 and rub_scale <= 1.0 and q_boost == 0.0 and clamped_strength <= 1.0)
            else _clamp(
                0.05
                + 0.05 * temp
                + 0.03 * max(0.0, rub_scale - 1.0)
                + 0.025 * min(1.0, q_boost)
                + 0.02 * max(0.0, clamped_strength - 1.0),
                0.05,
                0.14,
            )
        )
    )
    if piano_v2 and (temp > 0.0 or rub_scale > 1.0 or q_boost > 0.0):
        max_timing_q = _clamp(max_timing_q + 0.02 * temp, 0.06, 0.14)
    extra_timing_gain = (
        0.0
        if (temp == 0.0 and rub_scale <= 1.0 and q_boost == 0.0)
        else (0.65 + 0.55 * temp + 0.25 * max(0.0, rub_scale - 1.0) + 0.20 * min(1.0, q_boost))
    )
    if piano_v2:
        active_profile = style_profile if style_profile is not None else (1.35, 1.35, 1.15, 0.75)
        cov_cont, cov_cat = extract_v2_covariates(
            play_notes,
            slur_spans,
            dyn_planner,
            tempo_source,
            total_quarters,
            instrument=instrument,
            style_id=style_id,
            step_quarters=step_quarters,
            style_profile=active_profile,
        )
    else:
        cov_cont, cov_cat = extract_rich_covariates(
            play_notes,
            slur_spans,
            dyn_planner,
            tempo_source,
            total_quarters,
            instrument=instrument,
            style_id=style_id,
            step_quarters=step_quarters,
        )
    total_len = len(cov_cont[0])
    if piano_v2 and window_context == 48 and window_horizon == 24:
        w_ctx_max = 96
        w_hor_max = 32
        w_stride_max = 16 if window_stride == 12 else max(1, min(32, int(window_stride)))
    else:
        w_ctx_max = max(4, int(window_context))
        w_hor_max = max(1, int(window_horizon))
        w_stride_max = max(1, min(w_hor_max, int(window_stride)))

    if init_context is not None:
        init_ctx = min(w_ctx_max, max(4, min(int(init_context), max(4, total_len // 2))))
    elif piano_v2:
        init_ctx = min(32, max(8, total_len // 3)) if total_len >= 12 else min(w_ctx_max, max(4, total_len // 2))
    else:
        init_ctx = min(window_context, max(4, min(32, total_len // 2)))

    # Precompute full score expressive prior so rolling windows never collapse into damped self feedback
    if piano_v2:
        base_seed = build_expressive_seed(cov_cont[:14], total_len, style_id=style_id)
        full_seed = [
            list(base_seed[0]),
            list(base_seed[1]),
            list(base_seed[2]),
            list(base_seed[3]),
            [_clamp(0.55 * base_seed[2][i] + 0.12 * cov_cont[7][i], -1.5, 1.5) for i in range(total_len)],
            [0.0] * total_len,
            [0.15 if cov_cont[16][i] > 0.45 else 0.72 for i in range(total_len)],
        ]
    else:
        full_seed = build_expressive_seed(cov_cont, total_len, style_id=style_id)
        if dual_voice_velocity:
            full_seed[4] = [_clamp(0.55 * full_seed[2][i] + 0.12 * cov_cont[7][i], -1.0, 1.0) for i in range(total_len)]
    model = forecaster if forecaster is not None else load_timestral_forecaster(model_id, device=device)
    sig = inspect.signature(model.forecast)

    # Rolling buffer with raised cosine overlap blending prevents horizon boundary jumps
    running: list[list[float]] = [list(ch[:init_ctx]) for ch in full_seed]
    pos = init_ctx
    win_count = 0

    while pos < total_len:
        cur_ctx_start = max(0, pos - w_ctx_max)
        ctx_len = pos - cur_ctx_start
        ctx_slice: list[list[float]] = []
        for ch_idx in range(n_ch):
            lo, hi = active_bounds[ch_idx]
            ctx_slice.append(
                [
                    _clamp(
                        anchor * full_seed[ch_idx][cur_ctx_start + k]
                        + (1.0 - anchor) * running[ch_idx][cur_ctx_start + k],
                        lo,
                        hi,
                    )
                    for k in range(ctx_len)
                ]
            )
        pred_len = min(w_hor_max, total_len - pos)
        cont_slice = [c[cur_ctx_start:pos + pred_len] for c in cov_cont]
        cat_slice = [c[cur_ctx_start:pos + pred_len] for c in cov_cat]

        if piano_v2 and p_intensity > 0.0:
            mid_pred, low_pred, high_pred = _forecast_window(
                model,
                sig,
                ctx_slice,
                cont_slice,
                cat_slice,
                pred_len,
                clamped_q,
                return_bounds=True,
                n_ch=n_ch,
                low_q=0.2,
                high_q=0.8,
            )
            win_pred: list[list[float]] = []
            for ch_idx in range(n_ch):
                if ch_idx in (0, 2, 4, 5):
                    trend = _gaussian_smooth_1d(mid_pred[ch_idx], radius=8, sigma=4.0)
                    t_mean = sum(trend) / max(1, len(trend))
                    ref_scale = max(1e-4, 0.25 * active_scales[ch_idx])
                    rho = ar_rho[ch_idx]
                    sigma = math.sqrt(max(0.0, 1.0 - rho * rho))
                    seq: list[float] = []
                    for p_i in range(pred_len):
                        m_v = mid_pred[ch_idx][p_i]
                        lo_v = min(m_v, low_pred[ch_idx][p_i])
                        hi_v = max(m_v, high_pred[ch_idx][p_i])
                        u_det = math.tanh(1.1 * (trend[p_i] - t_mean) / ref_scale) * p_intensity
                        val = m_v + u_det * ((hi_v - m_v) if u_det >= 0.0 else (m_v - lo_v))
                        if temp > 0.0:
                            ar_state[ch_idx] = rho * ar_state[ch_idx] + sigma * rng.gauss(0.0, 1.0)
                            u_rand = _clamp(ar_state[ch_idx] * temp * 0.60, -1.0, 1.0)
                            val += 0.35 * u_rand * ((hi_v - m_v) if u_rand >= 0.0 else (m_v - lo_v))
                        seq.append(val)
                    win_pred.append(seq)
                else:
                    win_pred.append(list(mid_pred[ch_idx]))
        elif temp > 0.0 or q_boost > 0.0:
            mid_pred, low_pred, high_pred = _forecast_window(
                model,
                sig,
                ctx_slice,
                cont_slice,
                cat_slice,
                pred_len,
                clamped_q,
                return_bounds=True,
                n_ch=n_ch,
            )
            win_pred = []
            for ch_idx in range(n_ch):
                if piano_v2 and ch_idx == 6:
                    win_pred.append(list(mid_pred[ch_idx]))
                    continue
                rho = ar_rho[ch_idx]
                sigma = math.sqrt(max(0.0, 1.0 - rho * rho))
                m_mean = sum(mid_pred[ch_idx]) / max(1, pred_len)
                ref_scale = max(1e-4, 0.25 * active_scales[ch_idx])
                seq = []
                for p_i in range(pred_len):
                    m_v = mid_pred[ch_idx][p_i]
                    lo_v = min(m_v, low_pred[ch_idx][p_i])
                    hi_v = max(m_v, high_pred[ch_idx][p_i])
                    if q_boost > 0.0:
                        z = (m_v - m_mean) / ref_scale
                        u_det = math.tanh(0.85 * z) * q_boost
                        val = m_v + u_det * ((hi_v - m_v) if u_det >= 0.0 else (m_v - lo_v))
                        if temp > 0.0:
                            ar_state[ch_idx] = rho * ar_state[ch_idx] + sigma * rng.gauss(0.0, 1.0)
                            u_rand = _clamp(ar_state[ch_idx] * temp * 0.60, -1.0, 1.0)
                            val += 0.45 * u_rand * ((hi_v - m_v) if u_rand >= 0.0 else (m_v - lo_v))
                        seq.append(val)
                    else:
                        ar_state[ch_idx] = rho * ar_state[ch_idx] + sigma * rng.gauss(0.0, 1.0)
                        u = _clamp(ar_state[ch_idx] * temp * 0.60, -1.0, 1.0)
                        if u >= 0.0:
                            seq.append(m_v + u * (hi_v - m_v))
                        else:
                            seq.append(m_v + u * (m_v - lo_v))
                win_pred.append(seq)
        else:
            win_pred = _forecast_window(
                model, sig, ctx_slice, cont_slice, cat_slice, pred_len, clamped_q, n_ch=n_ch
            )
        win_count += 1

        # Keep timing channels gently centered around local phrase prior without erasing style biases
        anchored: list[list[float]] = []
        for ch_idx in range(n_ch):
            lo, hi = active_bounds[ch_idx]
            if ch_idx == 1 and max_timing_q > (0.06 if piano_v2 else 0.05):
                lo, hi = -max_timing_q, max_timing_q
            raw_vals = list(win_pred[ch_idx])
            dc_shift = 0.0
            if use_phrase_recenter and ch_idx in (0, 1) and len(raw_vals) >= 4:
                pred_mean = sum(raw_vals) / len(raw_vals)
                seed_seg = full_seed[ch_idx][pos:min(total_len, pos + pred_len)]
                seed_mean = (sum(seed_seg) / len(seed_seg)) if seed_seg else 0.0
                dc_shift = 0.5 * (pred_mean - seed_mean)
            anchored.append([_clamp(p_val - dc_shift, lo, hi) for p_val in raw_vals])

        cur_len = len(running[0])
        if cur_len > pos:
            overlap = min(cur_len - pos, pred_len)
            for k in range(overlap):
                w = 0.5 * (1.0 - math.cos(math.pi * (k + 1) / (overlap + 1)))
                for ch_idx in range(n_ch):
                    running[ch_idx][pos + k] = (1.0 - w) * running[ch_idx][pos + k] + w * anchored[ch_idx][k]
            for k in range(overlap, pred_len):
                for ch_idx in range(n_ch):
                    running[ch_idx].append(anchored[ch_idx][k])
        else:
            for ch_idx in range(n_ch):
                running[ch_idx].extend(anchored[ch_idx])

        if pos + pred_len >= total_len:
            break
        pos += min(w_stride_max, pred_len)

    if piano_v2:
        smoothed = [_smooth_series(ch[:total_len]) for ch in running[:6]]
        raw_ch6 = list(running[6][:total_len])
    else:
        smoothed = [_smooth_series(ch[:total_len]) for ch in running]
        raw_ch6 = []

    # Add contextual micro delay nuance on leaps and dense passages when humanization is enabled
    if extra_timing_gain > 0.0:
        interval_in_cov = cov_cont[1]
        density_cov = cov_cont[3]
        metrical_cov = cov_cont[7]
        enhanced_micro: list[float] = []
        for i in range(total_len):
            val = smoothed[1][i]
            if interval_in_cov[i] >= 4.0 / 12.0:
                val += 0.015 * min(1.5, interval_in_cov[i] * 2.0) * extra_timing_gain
            if temp > 0.0 and density_cov[i] > 0.75 and metrical_cov[i] < 0.5:
                val += rng.gauss(0.0, 0.008 * temp)
            if metrical_cov[i] >= 0.95:
                val *= 0.65
            enhanced_micro.append(_clamp(val, -max_timing_q, max_timing_q))
        smoothed[1] = enhanced_micro

    if piano_v2:
        ioi_cap = 0.24 * max(1.0, min(1.3, clamped_strength))
        log_ioi = [_clamp(v * clamped_strength, -ioi_cap, ioi_cap) for v in smoothed[0]]
        micro_off = [_clamp(v * clamped_strength, -0.06, 0.06) for v in smoothed[1]]
        vel_off = [_clamp(v * 16.0 * clamped_strength, -26.0, 26.0) for v in smoothed[2]]
        art_scales = [_clamp(1.0 + v * clamped_strength, 0.72, 1.18) for v in smoothed[3]]
        accomp_vel_off = [_clamp(v * 14.0 * clamped_strength, -22.0, 22.0) for v in smoothed[4]]
        async_off = [_clamp(v * clamped_strength, -0.08, 0.08) for v in smoothed[5]]
        harm_chg = cov_cont[16]
        cc64_curve = []
        for i, v in enumerate(raw_ch6):
            p = _clamp(0.52 + 1.45 * (v - 0.50), 0.0, 0.96)
            if harm_chg[i] > 0.55 and p < 0.62:
                p = min(p, 0.22)
            cc64_curve.append(p)
        cc_off = [_clamp(v * 16.0 * clamped_strength, -22.0, 22.0) for v in smoothed[2]]
    else:
        ioi_cap = 0.16 * max(1.0, min(1.35, clamped_strength))
        vel_cap = 14.0 * max(1.0, clamped_strength)
        cc_cap = 16.0 * max(1.0, clamped_strength)

        log_ioi = [_clamp(v * clamped_strength, -ioi_cap, ioi_cap) for v in smoothed[0]]
        micro_off = [_clamp(v * clamped_strength, -max_timing_q, max_timing_q) for v in smoothed[1]]
        vel_off = [_clamp(v * 14.0 * clamped_strength, -vel_cap, vel_cap) for v in smoothed[2]]
        accomp_vel_off = (
            [_clamp(v * 14.0 * clamped_strength, -vel_cap, vel_cap) for v in smoothed[4]]
            if dual_voice_velocity
            else []
        )
        art_scales = [_clamp(1.0 + v * clamped_strength, 0.75, 1.15) for v in smoothed[3]]
        async_off = []
        cc64_curve = []
        cc_off = [
            _clamp(v * 16.0 * clamped_strength, -cc_cap, cc_cap)
            for v in (smoothed[2] if dual_voice_velocity else smoothed[4])
        ]

    # Mark phrase boundaries where slur arches reset to keep rubato drift grounded
    step_f = float(step_quarters)
    phrase_bounds = [0]
    for s_q, _ in slur_spans:
        idx = int(round(float(s_q) / step_f))
        if 0 < idx < total_len:
            phrase_bounds.append(idx)

    return ExpressiveCurvePlan(
        step_quarters=step_quarters,
        model_id=model_id,
        strength=clamped_strength,
        quantile=clamped_q,
        velocity_offsets=vel_off,
        cc_offsets=cc_off,
        rubato_offsets=micro_off,
        log_ioi_ratios=log_ioi,
        articulation_scales=art_scales,
        phrase_bounds=sorted(set(phrase_bounds)),
        window_count=max(1, win_count),
        rubato_scale=rub_scale,
        max_timing_quarters=max_timing_q,
        use_tempo_rubato=True if piano_v2 else (rub_scale > 1.0),
        bloom_strength=bloom,
        phrase_breath_quarters=breath_q,
        quantile_boost=q_boost,
        accomp_velocity_offsets=accomp_vel_off,
        dual_voice_velocity=True if piano_v2 else dual_voice_velocity,
        hand_asynchrony_offsets=async_off,
        cc64_pedal_curve=cc64_curve,
        piano_v2=piano_v2,
        hand_asynchrony_scale=hand_asynchrony_scale,
    )

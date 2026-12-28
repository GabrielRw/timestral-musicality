import json
import pathlib

from fractions import Fraction
from sheet2midi.ingest.musicxml import load_musicxml
from sheet2midi.ingest.trompetbox import import_charlier_js
from sheet2midi.midi.smf import parse_midi, verify_midi, write_midi
from sheet2midi.realize.performance import realize_score
from sheet2midi.realize.timestral_curves import load_timestral_forecaster
from sheet2midi.schema import PedalEvent, ScoreIR, TempoMark


def _prepare_traumerei(score: ScoreIR) -> ScoreIR:
    """Restore a tempo marks after ritardandi and add uniform harmonic sustain pedaling."""
    cloned = ScoreIR.from_dict(score.to_dict())
    existing_marks = {(tm.measure, (tm.text or "").lower()) for tm in cloned.tempo_marks}
    for m_num in (9, 17):
        if (m_num, "a tempo") not in existing_marks:
            cloned.tempo_marks.append(TempoMark(measure=m_num, onset=Fraction(0), text="a tempo"))
    cloned.tempo_marks.sort(key=lambda tm: (tm.measure, tm.onset))

    part = cloned.parts[0]
    if not part.pedals:
        part.pedals.append(PedalEvent(measure=1, onset=Fraction(0), kind="down"))
        # Change pedal cleanly on barlines and half bars so chords stay clear and resonant
        for m_num in range(2, 25):
            part.pedals.append(PedalEvent(measure=m_num, onset=Fraction(0), kind="change"))
            if m_num not in (2, 6, 8, 10, 14, 18, 22, 24):
                part.pedals.append(PedalEvent(measure=m_num, onset=Fraction(2), kind="change"))
        part.pedals.append(PedalEvent(measure=24, onset=Fraction(15, 4), kind="up"))
    return cloned


def tick_to_seconds(tick: int, ppq: int, tempo_events: list[tuple[int, float]]) -> float:
    if tick <= 0 or ppq <= 0:
        return 0.0
    changes = sorted(tempo_events, key=lambda x: x[0]) if tempo_events else [(0, 120.0)]
    if changes[0][0] > 0:
        changes.insert(0, (0, 120.0))
    sec = 0.0
    for i, (ev_tick, bpm) in enumerate(changes):
        if ev_tick >= tick:
            break
        next_tick = changes[i + 1][0] if i + 1 < len(changes) else tick
        seg_end = min(tick, next_tick)
        if seg_end > ev_tick:
            sec += ((seg_end - ev_tick) / ppq) * (60.0 / max(1.0, float(bpm)))
    return sec


def slice_score_measures(score: ScoreIR, max_measure: int) -> ScoreIR:
    cloned = ScoreIR.from_dict(score.to_dict())
    cloned.tempo_marks = [tm for tm in cloned.tempo_marks if tm.measure <= max_measure]
    for part in cloned.parts:
        part.measures = [m for m in part.measures if m.number <= max_measure]
        valid_ev_ids = {ev.id for m in part.measures for ev in m.events}
        valid_nums = {m.number for m in part.measures}
        part.slurs = [
            sl for sl in part.slurs if sl.start_event_id in valid_ev_ids and sl.end_event_id in valid_ev_ids
        ]
        part.dynamics = [dm for dm in part.dynamics if dm.measure in valid_nums]
        part.hairpins = [
            hp for hp in part.hairpins if hp.start_measure in valid_nums and hp.end_measure in valid_nums
        ]
        part.expressions = [ex for ex in part.expressions if ex.measure in valid_nums]
    return cloned


def cc68_active_at(cc68_events: list[tuple[float, int]], t: float) -> bool:
    val = 0
    for ct, cval in cc68_events:
        if ct <= t + 0.005:
            val = cval
        else:
            break
    return val >= 64


def serialize_perf(perf, base_notes_sec: list[float] | None, info: dict) -> dict:
    tr = perf.tracks[0]
    ppq = perf.ppq
    tempos = perf.tempo_events

    cc11_events: list[list] = []
    cc64_events: list[list] = []
    cc68_events: list[tuple[float, int]] = []
    for cc in sorted(tr.ccs, key=lambda x: (x.tick, x.controller)):
        t_s = round(tick_to_seconds(cc.tick, ppq, tempos), 4)
        if cc.controller == 11:
            cc11_events.append([t_s, int(cc.value)])
        elif cc.controller == 64:
            cc64_events.append([t_s, int(cc.value)])
        elif cc.controller == 68:
            cc68_events.append((t_s, int(cc.value)))

    notes: list[list] = []
    prev_end = -99.0
    for n in sorted(tr.notes, key=lambda x: (x.tick_on, x.pitch)):
        t_on = round(tick_to_seconds(n.tick_on, ppq, tempos), 4)
        t_off = round(tick_to_seconds(n.tick_off, ppq, tempos), 4)
        dur = t_off - t_on
        connected = (t_on - prev_end) <= 0.045
        is_slurred = connected and cc68_active_at(cc68_events, t_on)
        articulation = "staccato" if (dur < 0.16 and not is_slurred) else ""
        notes.append([t_on, t_off, int(n.pitch), int(n.velocity), 1 if is_slurred else 0, articulation])
        prev_end = max(prev_end, t_off)

    max_dt_ms = 0.0
    if base_notes_sec is not None and len(base_notes_sec) == len(notes):
        max_dt_ms = round(max(abs(a[0] - b) * 1000.0 for a, b in zip(notes, base_notes_sec)), 1)

    vels = [n[3] for n in notes]
    bpms = [float(b) for _, b in tempos] if tempos else [120.0]
    return {
        "duration": round(float(info["duration_seconds"]), 3),
        "total_notes": int(info["total_notes"]),
        "uniq_vel": len(set(vels)),
        "vel_min": min(vels) if vels else 0,
        "vel_max": max(vels) if vels else 0,
        "cc11_count": len(cc11_events),
        "cc64_count": len(cc64_events),
        "tempo_events": len(tempos),
        "bpm_min": round(min(bpms), 1),
        "bpm_max": round(max(bpms), 1),
        "max_dt_ms": max_dt_ms,
        "notes": notes,
        "cc11": cc11_events,
        "cc64": cc64_events,
    }


def main() -> None:
    import os
    root = pathlib.Path(__file__).resolve().parents[1]
    local_examples = root / "examples"
    repo = pathlib.Path(os.environ.get("SHEET2MIDI_DIR", str(root.parent / "sheet2midi")))
    examples_dir = local_examples if local_examples.is_dir() else (repo / "examples")
    tb = pathlib.Path(os.environ.get("TROMPETBOX_DIR", str(root.parent / "TrompetBox")))
    midi_dir = root / "demo" / "midi"
    midi_dir.mkdir(parents=True, exist_ok=True)
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    model_zs = load_timestral_forecaster("timestral-5m", device="cpu")
    ckpt_piano = root / "checkpoints" / "piano-romantic"
    ckpt_concert = root / "checkpoints" / "piano-concert"
    ckpt_baroque = root / "checkpoints" / "piano-era-baroque"
    ckpt_classical = root / "checkpoints" / "piano-era-classical"
    ckpt_era_romantic = root / "checkpoints" / "piano-era-romantic"
    ckpt_impressionist = root / "checkpoints" / "piano-era-impressionist"
    ckpt_yarden = root / "checkpoints" / "piano-yarden"
    ckpt_huang = root / "checkpoints" / "piano-huang"
    ckpt_trumpet = root / "checkpoints" / "trumpet-aubier"
    model_ft = load_timestral_forecaster(str(ckpt_piano), device="cpu")
    model_concert = load_timestral_forecaster(str(ckpt_concert), device="cpu") if ckpt_concert.is_dir() else None
    model_baroque = load_timestral_forecaster(str(ckpt_baroque), device="cpu") if ckpt_baroque.is_dir() else None
    model_classical = load_timestral_forecaster(str(ckpt_classical), device="cpu") if ckpt_classical.is_dir() else None
    model_era_romantic = load_timestral_forecaster(str(ckpt_era_romantic), device="cpu") if ckpt_era_romantic.is_dir() else None
    model_impressionist = load_timestral_forecaster(str(ckpt_impressionist), device="cpu") if ckpt_impressionist.is_dir() else None
    model_yarden = load_timestral_forecaster(str(ckpt_yarden), device="cpu") if ckpt_yarden.is_dir() else None
    model_huang = load_timestral_forecaster(str(ckpt_huang), device="cpu") if ckpt_huang.is_dir() else None
    model_tpt = load_timestral_forecaster(str(ckpt_trumpet), device="cpu") if ckpt_trumpet.is_dir() else model_ft
    charlier_full = import_charlier_js(tb / "assets/charlier-study2.js", "2")
    charlier_open = slice_score_measures(charlier_full, max_measure=16)

    def _example(name: str) -> pathlib.Path:
        cand = examples_dir / name
        if cand.is_file():
            return cand
        return repo / "examples" / name

    specs = [
        ("bach_bwv846", "Bach Prelude in C (BWV 846, 19 bars)", "piano", ScoreIR.load_json(_example("bach_prelude_c_bwv846.json")), None),
        ("satie_gym1", "Satie Gymnopedie No. 1 (16 bars)", "piano", ScoreIR.load_json(_example("satie_gymnopedie_1.json")), None),
        ("traumerei", "Schumann Traumerei (Op. 15 No. 7)", "piano", _prepare_traumerei(load_musicxml(_example("schumann_traumerei.musicxml"))), 64.0),
        ("piano_fixture", "Polyphonic Piano Study", "piano", load_musicxml(_example("piano_polyphonic.musicxml")), None),
        ("charlier2", "Charlier Study 2 (opening 16 bars)", "trumpet", charlier_open, None),
        ("trumpet", "Expressive Trumpet Study", "trumpet", ScoreIR.load_json(_example("solo_trumpet_expressive.json")), None),
    ]
    payload: dict = {}

    for key, title, inst, score, default_bpm in specs:
        human_kw = (
            {
                "curve_strength": 0.75,
                "curve_temperature": 0.60,
                "curve_rubato": 1.65,
                "curve_bloom": 0.50,
                "curve_breath": 0.0,
            }
            if inst == "piano"
            else {
                "curve_strength": 0.80,
                "curve_temperature": 0.65,
                "curve_rubato": 1.85,
                "curve_bloom": 0.75,
                "curve_breath": 0.14,
            }
        )
        expr_kw = (
            {
                "curve_strength": 1.30,
                "curve_quantile_boost": 1.10,
                "curve_anchor": 0.35,
                "curve_init_context": 12,
                "curve_rubato": 1.85,
                "curve_temperature": 0.15,
                "curve_bloom": 0.55,
                "curve_breath": 0.0,
            }
            if inst == "piano"
            else {
                "curve_strength": 1.25,
                "curve_quantile_boost": 1.0,
                "curve_anchor": 0.35,
                "curve_init_context": 12,
                "curve_rubato": 1.85,
                "curve_temperature": 0.15,
                "curve_bloom": 0.80,
                "curve_breath": 0.14,
            }
        )
        concert_kw = {
            "curve_strength": 1.0,
            "curve_anchor": 0.40,
            "curve_rubato": 1.35,
            "curve_temperature": 0.0,
            "curve_bloom": 0.0,
            "curve_breath": 0.0,
            "curve_piano_v2": True,
            "curve_style_profile": (1.55, 1.55, 1.35, 0.82),
            "curve_phrase_intensity": 0.65,
            "curve_hand_asynchrony": 0.0,
            "curve_use_learned_pedal": True,
        }
        variants = [
            ("baseline", None, None, 0.5, 0, {}),
            ("zeroshot_q50", "timestral-5m", model_zs, 0.5, 0, {}),
            ("finetuned_classical", str(ckpt_piano), model_ft, 0.5, 0, {}),
            ("finetuned_romantic", str(ckpt_piano), model_ft, 0.5, 1, {}),
            ("finetuned_human", str(ckpt_piano), model_ft, 0.5, 1, human_kw),
            (
                "finetuned_expressive",
                str(ckpt_piano if inst == "piano" else ckpt_trumpet),
                model_ft if inst == "piano" else model_tpt,
                0.5,
                1,
                expr_kw,
            ),
        ]
        if inst == "piano" and model_concert is not None:
            variants.append(("finetuned_concert", str(ckpt_concert), model_concert, 0.5, 1, concert_kw))
        if inst == "piano" and key == "bach_bwv846":
            if model_baroque is not None:
                variants.append(("era_baroque", str(ckpt_baroque), model_baroque, 0.5, 0, {
                    **concert_kw,
                    "curve_genre": "baroque",
                    "curve_rubato": 0.90,
                    "curve_phrase_intensity": 0.30,
                }))
            if model_era_romantic is not None:
                variants.append(("era_romantic", str(ckpt_era_romantic), model_era_romantic, 0.5, 2, {
                    **concert_kw,
                    "curve_genre": "romantic",
                    "curve_rubato": 1.45,
                    "curve_phrase_intensity": 0.70,
                }))
        if inst == "piano" and key == "traumerei":
            if model_era_romantic is not None:
                variants.append(("era_romantic", str(ckpt_era_romantic), model_era_romantic, 0.5, 2, {
                    **concert_kw,
                    "curve_genre": "romantic",
                    "curve_rubato": 1.40,
                    "curve_phrase_intensity": 0.65,
                }))
            if model_baroque is not None:
                variants.append(("era_baroque", str(ckpt_baroque), model_baroque, 0.5, 0, {
                    **concert_kw,
                    "curve_genre": "baroque",
                    "curve_rubato": 0.85,
                    "curve_phrase_intensity": 0.25,
                }))
            if model_yarden is not None:
                variants.append(("yarden_romantic", str(ckpt_yarden), model_yarden, 0.5, 2, {
                    **concert_kw,
                    "curve_genre": "romantic",
                    "curve_rubato": 1.45,
                    "curve_phrase_intensity": 0.75,
                }))
            if model_huang is not None:
                variants.append(("huang_romantic", str(ckpt_huang), model_huang, 0.5, 2, {
                    **concert_kw,
                    "curve_genre": "romantic",
                    "curve_rubato": 1.35,
                    "curve_phrase_intensity": 0.68,
                }))
        if inst == "piano" and key == "satie_gym1":
            if model_impressionist is not None:
                variants.append(("era_impressionist", str(ckpt_impressionist), model_impressionist, 0.5, 3, {
                    **concert_kw,
                    "curve_genre": "impressionist",
                    "curve_rubato": 1.25,
                    "curve_phrase_intensity": 0.60,
                }))
            if model_baroque is not None:
                variants.append(("era_baroque", str(ckpt_baroque), model_baroque, 0.5, 0, {
                    **concert_kw,
                    "curve_genre": "baroque",
                    "curve_rubato": 0.85,
                    "curve_phrase_intensity": 0.25,
                }))
            if model_yarden is not None:
                variants.append(("yarden_impressionist", str(ckpt_yarden), model_yarden, 0.5, 3, {
                    **concert_kw,
                    "curve_genre": "impressionist",
                    "curve_rubato": 1.30,
                    "curve_phrase_intensity": 0.65,
                }))
        if inst == "trumpet":
            variants.append(("finetuned_trumpet", str(ckpt_trumpet), model_tpt, 0.5, 1, human_kw))
        score_out: dict = {"title": title, "instrument": inst, "variants": {}}
        base_onsets: list[float] | None = None
        for v_name, c_model, forecaster, q, style_id, extra_kw in variants:
            if c_model is None:
                perf = realize_score(score, ppq=960, default_bpm=default_bpm)
            else:
                kwargs = {
                    "ppq": 960,
                    "default_bpm": default_bpm,
                    "curve_model": c_model,
                    "curve_strength": 0.75,
                    "curve_quantile": q,
                    "curve_style_id": style_id,
                    "curve_anchor": 0.65,
                    "curve_forecaster": forecaster,
                }
                kwargs.update(extra_kw)
                perf = realize_score(score, **kwargs)
            mid_path = midi_dir / f"{key}_{v_name}.mid"
            mid_bytes = write_midi(perf, mid_path)
            info = parse_midi(mid_bytes)
            issues = verify_midi(info)
            if issues:
                raise RuntimeError(f"MIDI verify failed for {mid_path.name}: {issues}")
            v_data = serialize_perf(perf, base_onsets, info)
            if base_onsets is None:
                base_onsets = [n[0] for n in v_data["notes"]]
            score_out["variants"][v_name] = v_data
            print(
                f"Wrote {mid_path.name}: {v_data['total_notes']} notes, "
                f"dur={v_data['duration']}s, vel={v_data['vel_min']}..{v_data['vel_max']} "
                f"(uniq={v_data['uniq_vel']}), cc11={v_data['cc11_count']}, cc64={v_data['cc64_count']}, "
                f"bpm={v_data['bpm_min']}..{v_data['bpm_max']} ({v_data['tempo_events']} ev), "
                f"max_dt={v_data['max_dt_ms']}ms"
            )
        payload[key] = score_out

    json_path = results_dir / "trumpet_demo_data.json"
    json_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Saved {json_path} ({json_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

import json
import pathlib

from sheet2midi.ingest.musicxml import load_musicxml
from sheet2midi.midi.smf import parse_midi, verify_midi, write_midi
from sheet2midi.realize.performance import realize_score
from sheet2midi.realize.timestral_curves import load_timestral_forecaster
from sheet2midi.schema import ScoreIR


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


def serialize_perf(perf, base_notes_sec: list[dict] | None, info: dict) -> dict:
    tr = perf.tracks[0]
    ppq = perf.ppq
    tempos = perf.tempo_events
    notes = []
    for n in sorted(tr.notes, key=lambda x: (x.tick_on, x.pitch)):
        t_on = round(tick_to_seconds(n.tick_on, ppq, tempos), 4)
        t_off = round(tick_to_seconds(n.tick_off, ppq, tempos), 4)
        notes.append([t_on, t_off, int(n.pitch), int(n.velocity)])
    ccs = []
    for cc in sorted(tr.ccs, key=lambda x: (x.tick, x.controller)):
        if cc.controller in (1, 11, 64, 68):
            t_s = round(tick_to_seconds(cc.tick, ppq, tempos), 4)
            ccs.append([t_s, int(cc.controller), int(cc.value)])

    max_dt_ms = 0.0
    if base_notes_sec is not None and len(base_notes_sec) == len(notes):
        max_dt_ms = round(
            max(abs(a[0] - b["t_on"]) * 1000.0 for a, b in zip(notes, base_notes_sec)),
            1,
        )

    vels = [n[3] for n in notes]
    cc11_count = sum(1 for c in ccs if c[1] == 11)
    return {
        "duration": round(float(info["duration_seconds"]), 3),
        "total_notes": int(info["total_notes"]),
        "uniq_vel": len(set(vels)),
        "vel_min": min(vels) if vels else 0,
        "vel_max": max(vels) if vels else 0,
        "cc11_count": cc11_count,
        "max_dt_ms": max_dt_ms,
        "notes": notes,
        "ccs": ccs,
    }


def main() -> None:
    import os
    repo = pathlib.Path(os.environ.get("SHEET2MIDI_DIR", str(pathlib.Path(__file__).resolve().parents[2] / "sheet2midi")))
    out_dir = pathlib.Path(__file__).resolve().parents[1] / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_timestral_forecaster("timestral-5m", device="cpu")

    specs = [
        ("trumpet", "brass", ScoreIR.load_json(repo / "examples/solo_trumpet_expressive.json")),
        ("piano", "piano", load_musicxml(repo / "examples/piano_polyphonic.musicxml")),
    ]
    payload: dict = {}

    for key, inst_kind, score in specs:
        variants = [
            ("baseline", None, 0.5),
            ("timestral_q50", "timestral-5m", 0.5),
            ("timestral_q90", "timestral-5m", 0.9),
        ]
        score_out: dict = {"kind": inst_kind, "title": score.title, "variants": {}}
        base_notes_sec = None
        for v_name, c_model, q in variants:
            if c_model is None:
                perf = realize_score(score, ppq=960)
            else:
                perf = realize_score(
                    score,
                    ppq=960,
                    curve_model=c_model,
                    curve_strength=0.75,
                    curve_quantile=q,
                    curve_forecaster=model,
                )
            mid_path = out_dir / f"{key}_{v_name}.mid"
            mid_bytes = write_midi(perf, mid_path)
            info = parse_midi(mid_bytes)
            issues = verify_midi(info)
            if issues:
                raise RuntimeError(f"MIDI verify failed for {mid_path.name}: {issues}")
            v_data = serialize_perf(perf, base_notes_sec, info)
            if base_notes_sec is None:
                base_notes_sec = [{"t_on": n[0]} for n in v_data["notes"]]
            score_out["variants"][v_name] = v_data
            print(
                f"Wrote {mid_path.name}: {v_data['total_notes']} notes, "
                f"dur={v_data['duration']}s, vel={v_data['vel_min']}..{v_data['vel_max']} "
                f"(uniq={v_data['uniq_vel']}), cc11={v_data['cc11_count']}, max_dt={v_data['max_dt_ms']}ms"
            )
        payload[key] = score_out

    json_path = out_dir / "demo_data.json"
    json_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Saved {json_path} ({json_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

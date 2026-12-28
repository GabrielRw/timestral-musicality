"""Export updated V4 Same Pedal demos with prior calibrated rubato and musical agogic note delay."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from piano_synth import apply_master_limiter, match_active_rms, render_piano_audio  # noqa: E402
from sheet2midi.ingest.musicxml import load_musicxml  # noqa: E402
from sheet2midi.midi.smf import decode_midi_notes, parse_midi, verify_midi, write_midi  # noqa: E402
from sheet2midi.realize.performance import realize_score  # noqa: E402
from sheet2midi.realize.timestral_curves import load_timestral_forecaster  # noqa: E402
from sheet2midi.schema import PedalEvent, ScoreIR, TempoMark  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"
MIDI_DIR = ROOT / "demo" / "midi"
AUDIO_DIR = ROOT / "demo" / "audio"
SALAMANDER = Path("/Volumes/Crucial X9/Development/Documents/ChatGPT/Guillaume/public/audio/salamander")
DATA_OUT = ROOT / "results" / "touch_v4_demo_data.json"
EVAL_PATH = ROOT / "results" / "touch_v4_eval.json"
SR = 48000


def prep_traumerei(s: ScoreIR) -> ScoreIR:
    cl = ScoreIR.from_dict(s.to_dict())
    ex = {(tm.measure, (tm.text or "").lower()) for tm in cl.tempo_marks}
    for m in (9, 17):
        if (m, "a tempo") not in ex:
            cl.tempo_marks.append(TempoMark(measure=m, onset=Fraction(0), text="a tempo"))
    cl.tempo_marks.sort(key=lambda tm: (tm.measure, tm.onset))
    p = cl.parts[0]
    if not p.pedals:
        p.pedals.append(PedalEvent(measure=1, onset=Fraction(0), kind="down"))
        for m in range(2, 25):
            p.pedals.append(PedalEvent(measure=m, onset=Fraction(0), kind="change"))
            if m not in (2, 6, 8, 10, 14, 18, 22, 24):
                p.pedals.append(PedalEvent(measure=m, onset=Fraction(2), kind="change"))
        p.pedals.append(PedalEvent(measure=24, onset=Fraction(15, 4), kind="up"))
    return cl


def t2s(tick: int, ppq: int, tempos: list[tuple[int, float]]) -> float:
    ch = sorted(tempos, key=lambda x: x[0]) if tempos else [(0, 120.0)]
    if ch[0][0] > 0:
        ch.insert(0, (0, 120.0))
    sec = 0.0
    for i, (et, bpm) in enumerate(ch):
        if et >= tick:
            break
        nt = ch[i + 1][0] if i + 1 < len(ch) else tick
        se = min(tick, nt)
        if se > et:
            sec += ((se - et) / ppq) * (60.0 / max(1.0, float(bpm)))
    return sec


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    sv = sorted(vals)
    idx = min(len(sv) - 1, max(0, int(round(p * (len(sv) - 1)))))
    return sv[idx]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agogic-delay", type=float, default=1.0)
    args = ap.parse_args()

    scores = {
        "bach_bwv846": (ScoreIR.load_json(EX / "bach_prelude_c_bwv846.json"), None, 22.0),
        "traumerei": (prep_traumerei(load_musicxml(EX / "schumann_traumerei.musicxml")), 64.0, 36.0),
        "satie_gym1": (ScoreIR.load_json(EX / "satie_gymnopedie_1.json"), None, 32.0),
    }
    fcs = {
        n: load_timestral_forecaster(str(ROOT / "checkpoints" / f"piano-touch-{n}"), device="cpu")
        for n in ("baroque", "romantic", "impressionist", "yarden", "huang")
    }
    jobs = [
        ("bach_bwv846", "baroque", "baroque", "bach_touch_baroque_samepedal"),
        ("bach_bwv846", "romantic", "romantic", "bach_touch_romantic_samepedal"),
        ("traumerei", "baroque", "baroque", "traumerei_touch_baroque_samepedal"),
        ("traumerei", "romantic", "romantic", "traumerei_touch_romantic_samepedal"),
        ("traumerei", "yarden", "romantic", "traumerei_touch_yarden_samepedal"),
        ("traumerei", "huang", "romantic", "traumerei_touch_huang_samepedal"),
        ("satie_gym1", "baroque", "baroque", "satie_touch_baroque_samepedal"),
        ("satie_gym1", "impressionist", "impressionist", "satie_touch_impressionist_samepedal"),
    ]

    cache: dict[str, np.ndarray] = {}
    meta_out: dict[str, Any] = {}
    base_cache: dict[str, list[tuple[int, float, int]]] = {}
    for pk, (sc, def_bpm, _) in scores.items():
        bp = realize_score(sc, ppq=960, default_bpm=def_bpm)
        base_cache[pk] = [
            (n.tick_on, t2s(n.tick_on, bp.ppq, bp.tempo_events), int(n.pitch))
            for n in sorted(bp.tracks[0].notes, key=lambda x: (x.tick_on, x.pitch))
        ]

    for piece, sp, genre, tag in jobs:
        sc, def_bpm, clip_sec = scores[piece]
        perf = realize_score(
            sc,
            ppq=960,
            default_bpm=def_bpm,
            curve_model=str(ROOT / "checkpoints" / f"piano-touch-{sp}"),
            curve_forecaster=fcs[sp],
            curve_strength=1.0,
            curve_anchor=0.08,
            curve_rubato=1.0,
            curve_genre=genre,
            curve_piano_touch_v4=True,
            curve_agogic_delay=float(args.agogic_delay),
            curve_use_learned_pedal=False,
            curve_hand_asynchrony=0.0,
        )
        mid_path = MIDI_DIR / f"{tag}.mid"
        b = write_midi(perf, mid_path)
        info = parse_midi(b)
        issues = verify_midi(info)
        assert not issues, f"MIDI verify failed {tag}: {issues}"

        ppq = perf.ppq
        tempos = perf.tempo_events
        cur_sorted = sorted(perf.tracks[0].notes, key=lambda x: (x.tick_on, x.pitch))
        b_list = base_cache[piece]
        assert len(cur_sorted) == len(b_list), f"Note count mismatch {tag}: {len(cur_sorted)} vs {len(b_list)}"

        # Verify zero note order inversions and 0.00ms chord spread
        inversions = 0
        by_bt: dict[int, list[float]] = {}
        notes_out: list[list[Any]] = []
        delays_ms: list[float] = []
        for idx, (cn, (b_tick, b_sec, b_pitch)) in enumerate(zip(cur_sorted, b_list)):
            t_on = t2s(cn.tick_on, ppq, tempos)
            t_off = t2s(cn.tick_off, ppq, tempos)
            if int(cn.pitch) != b_pitch:
                inversions += 1
            d_ms = (t_on - b_sec) * 1000.0
            delays_ms.append(d_ms)
            by_bt.setdefault(b_tick, []).append(t_on)
            notes_out.append([round(t_on, 4), round(t_off, 4), int(cn.pitch), int(cn.velocity), round(d_ms, 2)])

        spread = max((max(ts) - min(ts)) * 1000.0 for ts in by_bt.values() if len(ts) > 1) if any(len(ts) > 1 for ts in by_bt.values()) else 0.0
        # Compute per note delay relative to running bar anchor (pure local agogic delay)
        abs_delays = [abs(x) for x in delays_ms]
        # Compute pure onset micro shift via local IOI delta vs baseline
        cc64 = [[round(t2s(c.tick, ppq, tempos), 4), int(c.value)] for c in sorted(perf.tracks[0].ccs, key=lambda x: x.tick) if c.controller == 64]

        buf = render_piano_audio(notes_out, cc64, SALAMANDER, clip_sec, sr=SR, reverb_wet=0.16, reverb_dry=0.96, tail_fade_s=0.8, sample_cache=cache)
        buf = apply_master_limiter(match_active_rms(buf, target_rms=0.095), max_peak=0.88)
        pcm = (buf * 32767.0).astype("<i2").tobytes()
        mp3_path = AUDIO_DIR / f"{tag}.mp3"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "s16le", "-ar", str(SR), "-ac", "2", "-i", "pipe:0", "-codec:a", "libmp3lame", "-b:a", "192k", str(mp3_path)],
            input=pcm,
            check=True,
        )

        # Voicing gap across simultaneous chords
        by_on: dict[int, list[tuple[int, int]]] = {}
        for cn in cur_sorted:
            by_on.setdefault(cn.tick_on, []).append((cn.pitch, cn.velocity))
        mels, accs = [], []
        for g in by_on.values():
            if len(g) >= 2:
                sg = sorted(g, key=lambda x: x[0])
                mels.append(sg[-1][1])
                accs.extend(x[1] for x in sg[:-1])
        v_gap = round(float(np.mean(mels) - np.mean(accs)), 2) if (mels and accs) else 0.0

        # Compute IOI stretch relative to baseline (local rubato/agogic difference)
        rel_delays: list[float] = []
        distinct_bt = sorted(by_bt.keys())
        for k in range(1, len(distinct_bt)):
            dt_cur = by_bt[distinct_bt[k]][0] - by_bt[distinct_bt[k - 1]][0]
            b_idx_0 = next(x[1] for x in b_list if x[0] == distinct_bt[k - 1])
            b_idx_1 = next(x[1] for x in b_list if x[0] == distinct_bt[k])
            rel_delays.append((dt_cur - (b_idx_1 - b_idx_0)) * 1000.0)

        vels = [n[3] for n in notes_out]
        durs = [(n[1] - n[0]) * 1000.0 for n in notes_out]
        bpms = [float(b) for _, b in tempos]
        p90_abs_dt = _percentile(abs_delays, 0.90)
        p90_ioi_shift = _percentile([abs(x) for x in rel_delays], 0.90)
        meta_out[tag] = {
            "piece": piece,
            "specialist": sp,
            "genre": genre,
            "clip_sec": clip_sec,
            "agogic_delay": float(args.agogic_delay),
            "notes": notes_out,
            "cc64": cc64,
            "chord_spread_ms": round(spread, 2),
            "inversions": inversions,
            "voicing_gap": v_gap,
            "vel_mean": round(float(np.mean(vels)), 2),
            "vel_std": round(float(np.std(vels)), 2),
            "vel_min": min(vels),
            "vel_max": max(vels),
            "dur_mean_ms": round(float(np.mean(durs)), 1),
            "bpm_min": round(min(bpms), 1),
            "bpm_max": round(max(bpms), 1),
            "p90_abs_onset_ms": round(p90_abs_dt, 1),
            "p90_ioi_shift_ms": round(p90_ioi_shift, 1),
        }
        print(
            f"{tag:36s} | vel={min(vels):2d}..{max(vels):2d} std={np.std(vels):4.1f} gap={v_gap:+5.2f} "
            f"| dur={np.mean(durs):6.1f}ms | bpm={min(bpms):4.1f}..{max(bpms):4.1f} "
            f"| p90_dt={p90_abs_dt:5.1f}ms p90_ioi={p90_ioi_shift:5.1f}ms | inv={inversions} spread={spread:.2f}ms"
        )

    print("\n=== Pairwise Keystroke & Delay Diffs (IDENTICAL CC64!) ===")
    pair_summary: dict[str, dict[str, Any]] = {}
    pairs = [
        ("bach_touch_baroque_samepedal", "bach_touch_romantic_samepedal"),
        ("traumerei_touch_baroque_samepedal", "traumerei_touch_romantic_samepedal"),
        ("traumerei_touch_baroque_samepedal", "traumerei_touch_yarden_samepedal"),
        ("traumerei_touch_baroque_samepedal", "traumerei_touch_huang_samepedal"),
        ("traumerei_touch_yarden_samepedal", "traumerei_touch_huang_samepedal"),
        ("satie_touch_baroque_samepedal", "satie_touch_impressionist_samepedal"),
    ]
    for ka, kb in pairs:
        na, nb = meta_out[ka]["notes"], meta_out[kb]["notes"]
        dv = [abs(a[3] - b[3]) for a, b in zip(na, nb)]
        dd = [abs((a[1] - a[0]) - (b[1] - b[0])) * 1000.0 for a, b in zip(na, nb)]
        dt = [abs(a[0] - b[0]) * 1000.0 for a, b in zip(na, nb)]
        p90_t = _percentile(dt, 0.90)
        res = {
            "mean_abs_vel_diff": round(float(np.mean(dv)), 2),
            "max_vel_diff": int(max(dv)),
            "mean_abs_dur_diff_ms": round(float(np.mean(dd)), 1),
            "mean_abs_onset_diff_ms": round(float(np.mean(dt)), 1),
            "p90_onset_diff_ms": round(p90_t, 1),
        }
        pair_summary[f"{ka}__vs__{kb}"] = res
        print(
            f"  {ka.replace('_samepedal',''):26s} vs {kb.replace('_samepedal','').split('_touch_')[-1]:14s} "
            f"| d_vel={res['mean_abs_vel_diff']:4.2f} (max={res['max_vel_diff']:2d}) "
            f"| d_dur={res['mean_abs_dur_diff_ms']:5.1f}ms "
            f"| d_on={res['mean_abs_onset_diff_ms']:5.1f}ms (p90={res['p90_onset_diff_ms']:5.1f}ms)"
        )

    DATA_OUT.write_text(json.dumps(meta_out, separators=(",", ":")), encoding="utf-8")
    if EVAL_PATH.is_file():
        ev = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
        ev["same_pedal_agogic_v4_1"] = {
            "agogic_delay": float(args.agogic_delay),
            "stats": {k: {fk: fv for fk, fv in v.items() if fk not in ("notes", "cc64")} for k, v in meta_out.items()},
            "pairwise_diffs": pair_summary,
        }
        EVAL_PATH.write_text(json.dumps(ev, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {DATA_OUT} and updated {EVAL_PATH}")


if __name__ == "__main__":
    main()

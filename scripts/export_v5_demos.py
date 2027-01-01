"""Export V4 vs V5 (Timestral-5M + 4 Pure NumPy Forest Floors + DP Pedal) A/B demos and Salamander MP3s."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from piano_synth import apply_master_limiter, match_active_rms, render_piano_audio
from sheet2midi.ingest.musicxml import load_musicxml
from sheet2midi.midi.smf import parse_midi, verify_midi, write_midi
from sheet2midi.realize.performance import realize_score
from sheet2midi.realize.timestral_curves import load_timestral_forecaster
from sheet2midi.schema import ScoreIR

from timestral_musicality.v5 import (
    V5ForestBundle,
    extract_score_table,
    realize_score_v5,
)

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"
MIDI_DIR = ROOT / "demo" / "midi"
AUDIO_DIR = ROOT / "demo" / "audio"
SALAMANDER = Path("/Volumes/Crucial X9/Development/Documents/ChatGPT/Guillaume/public/audio/salamander")
EVAL_OUT = ROOT / "results" / "v5_hybrid_eval.json"
SR = 48000


def _perf_metrics(perf: Any, score: ScoreIR, label: str) -> dict[str, Any]:
    track = perf.tracks[0]
    notes = sorted(track.notes, key=lambda n: (n.tick_on, n.pitch))
    vels = np.array([float(n.velocity) for n in notes], dtype=np.float64)
    bpms = [float(b) for _, b in perf.tempo_events] if perf.tempo_events else [100.0]

    # Measure melody (highest note in chord) vs accompaniment (rest) velocity gap
    by_tick: dict[int, list[Any]] = {}
    for n in notes:
        by_tick.setdefault(n.tick_on, []).append(n)
    mel_v: list[float] = []
    acc_v: list[float] = []
    spreads_ms: list[float] = []
    tempos = sorted(perf.tempo_events, key=lambda x: x[0]) if perf.tempo_events else [(0, 100.0)]
    ppq = perf.ppq

    def _t2s(tk: int) -> float:
        sec = 0.0
        for i, (et, bpm) in enumerate(tempos):
            if et >= tk:
                break
            nt = tempos[i + 1][0] if i + 1 < len(tempos) else tk
            se = min(tk, nt)
            if se > et:
                sec += ((se - et) / ppq) * (60.0 / max(1.0, float(bpm)))
        return sec

    for grp in by_tick.values():
        if len(grp) >= 2:
            top = max(grp, key=lambda x: x.pitch)
            mel_v.append(float(top.velocity))
            for x in grp:
                if x is not top:
                    acc_v.append(float(x.velocity))
            ts = [_t2s(x.tick_on) for x in grp]
            spreads_ms.append((max(ts) - min(ts)) * 1000.0)

    cc64 = [cc for cc in track.ccs if cc.controller == 64]
    half_pedal = sum(1 for cc in cc64 if 10 <= cc.value <= 90)
    unique_cc64 = len({int(cc.value) for cc in cc64})
    _ = extract_score_table(score, part_index=0)

    return {
        "label": label,
        "notes": len(notes),
        "duration_s": round(float(perf.duration_seconds), 2),
        "vel_min": int(vels.min()) if len(vels) else 0,
        "vel_max": int(vels.max()) if len(vels) else 0,
        "vel_unique": len({int(v) for v in vels}),
        "vel_std": round(float(np.std(vels)), 2) if len(vels) else 0.0,
        "melody_minus_accomp": round(float(np.mean(mel_v) - np.mean(acc_v)), 2) if (mel_v and acc_v) else 0.0,
        "bpm_min": round(min(bpms), 1),
        "bpm_max": round(max(bpms), 1),
        "cc64_events": len(cc64),
        "cc64_half_pedal_events": half_pedal,
        "cc64_unique_levels": unique_cc64,
        "max_chord_spread_ms": round(max(spreads_ms, default=0.0), 3),
    }


def _render_mp3(perf: Any, mp3_path: Path, cache: dict[str, np.ndarray], max_sec: float) -> None:
    if not SALAMANDER.exists():
        print(f"  Salamander samples missing; skipping MP3 {mp3_path.name}")
        return
    track = perf.tracks[0]
    ppq = perf.ppq
    tempos = sorted(perf.tempo_events, key=lambda x: x[0]) if perf.tempo_events else [(0, 100.0)]

    def _t2s(tk: int) -> float:
        sec = 0.0
        for i, (et, bpm) in enumerate(tempos):
            if et >= tk:
                break
            nt = tempos[i + 1][0] if i + 1 < len(tempos) else tk
            se = min(tk, nt)
            if se > et:
                sec += ((se - et) / ppq) * (60.0 / max(1.0, float(bpm)))
        return sec

    notes_list = [[_t2s(n.tick_on), _t2s(n.tick_off), int(n.pitch), int(n.velocity)] for n in track.notes]
    cc64_list = [[_t2s(cc.tick), float(cc.value)] for cc in track.ccs if cc.controller == 64]
    clip_sec = min(float(max_sec), float(perf.duration_seconds) + 2.0)

    audio = render_piano_audio(notes_list, cc64_list, SALAMANDER, clip_sec, sr=SR, sample_cache=cache)
    audio = match_active_rms(audio)
    audio = apply_master_limiter(audio)
    wav_tmp = mp3_path.with_suffix(".wav")
    import wave

    pcm = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_tmp), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(wav_tmp), "-codec:a", "libmp3lame", "-qscale:a", "2", str(mp3_path)],
        check=True,
    )
    wav_tmp.unlink(missing_ok=True)


def main() -> None:
    bundle = V5ForestBundle.load(ROOT / "checkpoints" / "v5-forests")
    report_path = ROOT / "checkpoints" / "v5-forests" / "training_report.json"
    training_report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}

    jobs = [
        ("bach_bwv846", ScoreIR.load_json(EX / "bach_prelude_c_bwv846.json"), "baroque", "baroque", "Bach", None, 28.0),
        ("satie_gym1", ScoreIR.load_json(EX / "satie_gymnopedie_1.json"), "impressionist", "impressionist", "Satie", None, 38.0),
        ("traumerei_yarden", load_musicxml(EX / "schumann_traumerei.musicxml"), "yarden", "romantic", "Schumann", 64.0, 42.0),
    ]

    MIDI_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    cache: dict[str, np.ndarray] = {}
    results: dict[str, Any] = {"forest_training_report": training_report, "pieces": {}}

    for key, score, specialist, genre, composer, def_bpm, max_sec in jobs:
        ckpt = str(ROOT / "checkpoints" / f"piano-touch-{specialist}")
        fc = load_timestral_forecaster(ckpt, device="cpu")

        # V4 baseline (same Timestral-5M specialist without V5 forest floors)
        v4_perf = realize_score(
            score,
            ppq=960,
            default_bpm=def_bpm,
            curve_model=ckpt,
            curve_forecaster=fc,
            curve_strength=1.0,
            curve_anchor=0.08,
            curve_rubato=1.0,
            curve_genre=genre,
            curve_piano_touch_v4=True,
            curve_agogic_delay=1.0,
            curve_use_learned_pedal=False,
            curve_hand_asynchrony=0.0,
        )
        v4_mid = MIDI_DIR / f"{key}_v4_ref.mid"
        v4_bytes = write_midi(v4_perf, v4_mid)
        assert verify_midi(parse_midi(v4_bytes)) == [], f"V4 verify failed for {key}"

        # V5 hybrid (Timestral-5M specialist + 4 Pure NumPy Forest Floors + DP Half Pedal)
        v5_perf, v5_stats = realize_score_v5(
            score,
            forest_bundle=bundle,
            curve_model=ckpt,
            curve_forecaster=fc,
            genre=genre,
            composer=composer,
            ppq=960,
            default_bpm=def_bpm,
            curve_strength=1.0,
            curve_anchor=0.08,
            curve_rubato=1.0,
            curve_agogic_delay=1.0,
        )
        v5_mid = MIDI_DIR / f"{key}_v5_hybrid.mid"
        v5_bytes = write_midi(v5_perf, v5_mid)
        assert verify_midi(parse_midi(v5_bytes)) == [], f"V5 verify failed for {key}"

        v5_mp3 = AUDIO_DIR / f"{key}_v5_hybrid.mp3"
        _render_mp3(v5_perf, v5_mp3, cache, max_sec=max_sec)

        m_v4 = _perf_metrics(v4_perf, score, "V4 Timestral Touch")
        m_v5 = _perf_metrics(v5_perf, score, "V5 Hybrid (Timestral + 4 Forests)")
        m_v5["v5_stats"] = v5_stats
        results["pieces"][key] = {"v4": m_v4, "v5": m_v5}
        print(f"=== {key} ===")
        print("  V4:", json.dumps(m_v4))
        print("  V5:", json.dumps(m_v5))

    EVAL_OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {EVAL_OUT}")


if __name__ == "__main__":
    main()

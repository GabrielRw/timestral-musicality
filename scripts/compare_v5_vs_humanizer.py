"""Fair side by side A/B comparison: Timestral Musicality V5 Hybrid vs microbians/humanizer 1.0.

Reads identically sourced MIDI realizations (V5 Hybrid vs microbians/humanizer 1.0),
computes identical objective telemetry using 35 ms onset clustering, renders every clip
through the identical Yamaha C5 Salamander piano synth + mastering chain, and writes
results/v5_vs_humanizer_ab.json.

All third party audio stays strictly outside git in the target artifact folder.
"""

from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import mido
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from piano_synth import apply_master_limiter, match_active_rms, render_piano_audio

ROOT = Path(__file__).resolve().parents[1]
MIDI_DIR = ROOT / "demo" / "midi"
HZ_OUT = Path("/tmp/humanizer_ab/out")
SALAMANDER = Path("/Volumes/Crucial X9/Development/Documents/ChatGPT/Guillaume/public/audio/salamander")
AUDIO_OUT = Path("/Users/gabriel/.gemini/antigravity/brain/5c5fbae9-0863-4b16-a9af-0674028e9b82/v5_vs_humanizer")
JSON_OUT = ROOT / "results" / "v5_vs_humanizer_ab.json"
SR = 48000
CLUSTER_TOL_S = 0.035


def parse_midi_seconds(path: Path) -> tuple[list[list[float]], list[list[float]], float]:
    """Decode a MIDI file via mido into (notes, cc64, total_duration_s)."""
    mf = mido.MidiFile(str(path))
    merged = mido.merge_tracks(mf.tracks)
    ppq = mf.ticks_per_beat
    tempo = 500000  # default 120 BPM
    t_s = 0.0
    active: dict[tuple[int, int], list[tuple[float, int]]] = {}
    notes: list[list[float]] = []
    cc64: list[list[float]] = []

    for msg in merged:
        if msg.time > 0:
            t_s += mido.tick2second(msg.time, ppq, tempo)
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            active.setdefault((msg.channel, msg.note), []).append((t_s, int(msg.velocity)))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (msg.channel, msg.note)
            if active.get(key):
                on_s, vel = active[key].pop(0)
                if t_s > on_s:
                    notes.append([on_s, t_s, int(msg.note), vel])
        elif msg.type == "control_change" and msg.control == 64:
            cc64.append([t_s, float(msg.value)])

    # Close any hanging notes gracefully
    for (_, pitch), stack in active.items():
        for on_s, vel in stack:
            if t_s > on_s:
                notes.append([on_s, t_s, int(pitch), vel])

    notes.sort(key=lambda r: (r[0], r[2]))
    cc64.sort(key=lambda r: r[0])
    return notes, cc64, float(max(t_s, max((n[1] for n in notes), default=0.0)))


def shift_to_zero(
    notes: list[list[float]],
    cc64: list[list[float]],
) -> tuple[list[list[float]], list[list[float]], float]:
    """Shift leading silence so the first note starts at 0.0 s for fair A/B audio."""
    if not notes:
        return notes, cc64, 0.0
    lead = notes[0][0]
    if lead <= 0.005:
        return notes, cc64, 0.0
    notes_s = [[n[0] - lead, n[1] - lead, n[2], n[3]] for n in notes]
    cc64_s = [[max(0.0, c[0] - lead), c[1]] for c in cc64 if c[0] >= lead - 0.5]
    return notes_s, cc64_s, float(lead)


def compute_metrics(
    notes: list[list[float]],
    cc64: list[list[float]],
    duration_s: float,
    *,
    label: str,
    inference_s: float | None,
    cold_total_s: float | None,
    model_size_mb: float,
) -> dict[str, Any]:
    """Compute identical timing, velocity, voicing, and pedal metrics."""
    vels = np.array([n[3] for n in notes], dtype=np.float64)

    # Cluster onsets within CLUSTER_TOL_S (35 ms) so neither engine is favored by ticks
    clusters: list[list[list[float]]] = []
    for n in notes:
        if not clusters or (n[0] - clusters[-1][0][0]) > CLUSTER_TOL_S:
            clusters.append([n])
        else:
            clusters[-1].append(n)

    mel_v: list[float] = []
    acc_v: list[float] = []
    spreads_ms: list[float] = []
    cluster_onsets: list[float] = []

    for grp in clusters:
        cluster_onsets.append(float(np.mean([x[0] for x in grp])))
        if len(grp) >= 2:
            top = max(grp, key=lambda x: x[2])
            mel_v.append(float(top[3]))
            for x in grp:
                if x is not top:
                    acc_v.append(float(x[3]))
            ts = [x[0] for x in grp]
            spreads_ms.append((max(ts) - min(ts)) * 1000.0)

    # Inter onset interval CV between clusters (measures timing breathing / rubato)
    iois = np.diff(np.array(cluster_onsets, dtype=np.float64)) if len(cluster_onsets) >= 3 else np.array([], dtype=np.float64)
    iois = iois[iois > 0.04]
    ioi_cv = float(np.std(iois) / np.mean(iois)) if len(iois) >= 2 and np.mean(iois) > 0 else 0.0

    # Pedal duty cycle: fraction of sounding duration with CC64 >= 32
    t_start = notes[0][0] if notes else 0.0
    t_end = notes[-1][1] if notes else duration_s
    span = max(1e-6, t_end - t_start)
    cur_t = t_start
    cur_val = 0.0
    down_s = 0.0
    for ct, cval in cc64:
        if ct <= t_start:
            cur_val = cval
            continue
        seg_end = min(ct, t_end)
        if seg_end > cur_t and cur_val >= 32.0:
            down_s += seg_end - cur_t
        cur_t = max(cur_t, seg_end)
        cur_val = cval
        if ct >= t_end:
            break
    if t_end > cur_t and cur_val >= 32.0:
        down_s += t_end - cur_t

    half_pedal = sum(1 for _, v in cc64 if 10.0 <= v <= 90.0)
    unique_cc64 = len({round(v) for _, v in cc64})

    return {
        "label": label,
        "notes": len(notes),
        "duration_s": round(duration_s, 2),
        "sounding_span_s": round(span, 2),
        "vel_min": int(vels.min()) if len(vels) else 0,
        "vel_max": int(vels.max()) if len(vels) else 0,
        "vel_mean": round(float(np.mean(vels)), 2) if len(vels) else 0.0,
        "vel_std": round(float(np.std(vels)), 2) if len(vels) else 0.0,
        "vel_unique": len({round(v) for v in vels}),
        "melody_minus_accomp": round(float(np.mean(mel_v) - np.mean(acc_v)), 2) if (mel_v and acc_v) else 0.0,
        "chord_groups": len(spreads_ms),
        "chord_spread_median_ms": round(float(np.median(spreads_ms)), 2) if spreads_ms else 0.0,
        "chord_spread_p95_ms": round(float(np.percentile(spreads_ms, 95)), 2) if spreads_ms else 0.0,
        "chord_spread_max_ms": round(float(max(spreads_ms)), 2) if spreads_ms else 0.0,
        "ioi_cv": round(ioi_cv, 3),
        "cc64_events": len(cc64),
        "cc64_half_pedal_events": half_pedal,
        "cc64_down_fraction": round(float(down_s / span), 3),
        "cc64_unique_levels": unique_cc64,
        "inference_s": inference_s,
        "cold_total_s": cold_total_s,
        "model_size_mb": model_size_mb,
    }


def write_mp3(audio: np.ndarray, mp3_path: Path) -> None:
    """Encode stereo float32 audio array to MP3 via ffmpeg."""
    wav_tmp = mp3_path.with_suffix(".wav")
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


def fade_out_tail(audio: np.ndarray, fade_s: float = 0.6) -> np.ndarray:
    """Apply smooth cosine fade out on the end of a trimmed excerpt."""
    out = audio.copy()
    n = min(len(out), round(fade_s * SR))
    if n > 0:
        ramp = (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, n, dtype=np.float32))))[:, None]
        out[-n:] *= ramp
    return out


def render_clip(
    notes: list[list[float]],
    cc64: list[list[float]],
    cache: dict[str, np.ndarray],
    clip_sec: float,
) -> np.ndarray:
    """Render MIDI notes and CC64 through identical Salamander synth and mastering."""
    raw = render_piano_audio(notes, cc64, SALAMANDER, clip_sec, sr=SR, sample_cache=cache)
    matched = match_active_rms(raw)
    limited = apply_master_limiter(matched)
    return fade_out_tail(limited, 0.5)


def main() -> None:
    AUDIO_OUT.mkdir(parents=True, exist_ok=True)
    v5_timings = json.loads(Path("/tmp/humanizer_ab/v5_timings.json").read_text(encoding="utf-8"))
    hz_timings = json.loads(Path("/tmp/humanizer_ab/humanizer_timings.json").read_text(encoding="utf-8"))
    sizes = json.loads(Path("/tmp/humanizer_ab/model_sizes.json").read_text(encoding="utf-8"))

    # Use rawmid for Traumerei so both engines play the exact same 461 note events and repeats
    pieces = [
        (
            "traumerei_yarden",
            MIDI_DIR / "traumerei_yarden_v5_hybrid.mid",
            HZ_OUT / "traumerei_yarden_humanizer_from_rawmid.mid",
            42.0,
            "outside ASAP (DCMLab MusicXML -> identical 461 note raw MIDI input)",
            3.97,
        ),
        (
            "satie_gym1",
            MIDI_DIR / "satie_gym1_v5_hybrid.mid",
            HZ_OUT / "satie_gym1_humanizer.mid",
            38.0,
            "outside ASAP (identical 83 note MusicXML input)",
            hz_timings.get("satie_gym1"),
        ),
        (
            "bach_bwv846",
            MIDI_DIR / "bach_bwv846_v5_hybrid.mid",
            HZ_OUT / "bach_bwv846_humanizer.mid",
            28.0,
            "inside ASAP v1.0 training set for humanizer (identical 304 note MusicXML input)",
            hz_timings.get("bach_bwv846"),
        ),
    ]

    cache: dict[str, np.ndarray] = {}
    results: dict[str, Any] = {
        "cluster_tolerance_ms": int(CLUSTER_TOL_S * 1000),
        "sample_rate_hz": SR,
        "synth": "Yamaha C5 Salamander + continuous half pedal + velocity warmth + concert hall reverb + RMS match + limiter",
        "model_sizes_mb": sizes,
        "pieces": {},
    }

    for key, v5_mid, hz_mid, clip_sec, dataset_note, hz_cold_s in pieces:
        v5_notes, v5_cc64, v5_dur = parse_midi_seconds(v5_mid)
        hz_notes, hz_cc64, hz_dur = parse_midi_seconds(hz_mid)

        v5_t = v5_timings["pieces"][key]
        m_v5 = compute_metrics(
            v5_notes,
            v5_cc64,
            v5_dur,
            label="Timestral V5 Hybrid",
            inference_s=v5_t["infer_s"],
            cold_total_s=v5_t["cold_total_s"],
            model_size_mb=sizes["v5_total_single_specialist_mb"],
        )
        m_hz = compute_metrics(
            hz_notes,
            hz_cc64,
            hz_dur,
            label="microbians/humanizer 1.0",
            inference_s=None,
            cold_total_s=hz_cold_s,
            model_size_mb=sizes["humanizer_v1_total_mb"],
        )

        # Shift leading silence solely for aligned A/B audio listening
        v5_n_audio, v5_c_audio, v5_lead = shift_to_zero(v5_notes, v5_cc64)
        hz_n_audio, hz_c_audio, hz_lead = shift_to_zero(hz_notes, hz_cc64)
        m_v5["lead_silence_trimmed_s"] = round(v5_lead, 3)
        m_hz["lead_silence_trimmed_s"] = round(hz_lead, 3)

        print(f"Rendering {key} ({clip_sec:.0f}s each)...")
        a_v5 = render_clip(v5_n_audio, v5_c_audio, cache, clip_sec)
        a_hz = render_clip(hz_n_audio, hz_c_audio, cache, clip_sec)

        v5_mp3 = AUDIO_OUT / f"{key}_v5_hybrid.mp3"
        hz_mp3 = AUDIO_OUT / f"{key}_humanizer_v1.mp3"
        write_mp3(a_v5, v5_mp3)
        write_mp3(a_hz, hz_mp3)

        ab_path: str | None = None
        if key in ("traumerei_yarden", "satie_gym1"):
            n20 = int(20.0 * SR)
            gap = np.zeros((int(1.0 * SR), 2), dtype=np.float32)
            seq = np.concatenate([fade_out_tail(a_v5[:n20], 0.4), gap, fade_out_tail(a_hz[:n20], 0.4)], axis=0)
            ab_mp3 = AUDIO_OUT / f"{key}_ab_v5_then_humanizer.mp3"
            write_mp3(seq, ab_mp3)
            ab_path = str(ab_mp3)

        results["pieces"][key] = {
            "dataset_note": dataset_note,
            "v5_hybrid": m_v5,
            "humanizer_v1": m_hz,
            "audio": {
                "v5_mp3": str(v5_mp3),
                "humanizer_mp3": str(hz_mp3),
                "ab_seq_mp3": ab_path,
            },
        }
        print(f"=== {key} ===")
        print("  V5:", json.dumps(m_v5))
        print("  HZ:", json.dumps(m_hz))

    JSON_OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {JSON_OUT}")


if __name__ == "__main__":
    main()

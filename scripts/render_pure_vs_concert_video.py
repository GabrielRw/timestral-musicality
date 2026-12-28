"""Render a combined 1280x720 30fps Pure Score MIDI vs Timestral Concert Pianist showcase video.

Starts with Schumann Traumerei (opening A section, pickup + bars 1 to 8) and continues with
Satie Gymnopedie No. 1 (bars 3 to 9), using identical Yamaha C5 Salamander piano samples,
concert hall convolution reverb, and per clip active RMS loudness matching.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from piano_reverb import apply_concert_hall_reverb
from sheet2midi.ingest.musicxml import load_musicxml
from sheet2midi.midi.smf import parse_midi, verify_midi, write_midi
from sheet2midi.realize.ornaments import (
    expand_arpeggio,
    expand_graces,
    expand_mordent,
    expand_trill,
    expand_turn,
)
from sheet2midi.realize.performance import RealizedNote, RealizedPerformance, RealizedTrack
from sheet2midi.realize.timeline import build_play_notes, unroll_part_measures
from sheet2midi.schema import ScoreIR

REPO_DIR = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_DIR / "examples"
DEMO_DIR = REPO_DIR / "demo"
MIDI_DIR = DEMO_DIR / "midi"
AUDIO_DIR = DEMO_DIR / "audio"
VIDEO_DIR = DEMO_DIR / "video"
SALAMANDER_DIR = Path(os.environ.get("SALAMANDER_DIR", str(REPO_DIR / "local_audio" / "salamander")))
DATA_PATH = REPO_DIR / "results" / "trumpet_demo_data.json"

WAV_PATH = Path("/tmp/pure_vs_concert_audio.wav")
MP4_PATH = VIDEO_DIR / "schumann_satie_pure_vs_concert.mp4"
MP3_SCHUMANN_PURE = AUDIO_DIR / "traumerei_pure_midi.mp3"
MP3_SATIE_PURE = AUDIO_DIR / "satie_pure_midi.mp3"

W, H = 1280, 720
FPS = 30
SR = 48000
PPQ = 960

MAIN_INTRO_SEC = 2.2
TRANS_LONG_SEC = 1.4
TRANS_SHORT_SEC = 1.0
PART_GAP_SEC = 1.5
OUTRO_SEC = 4.2

BG = (15, 18, 24)
CARD = (23, 27, 36)
BORDER = (46, 53, 68)
TEXT_FG = (238, 242, 248)
TEXT_MUTED = (148, 163, 184)
GRID_LINE = (35, 41, 54)
SLATE = (148, 163, 184)
EMERALD = (34, 197, 94)

SALAMANDER_LAYERS = [1, 4, 8, 12, 16]
SALAMANDER_PITCHES = ["C", "", "", "Ds", "", "", "Fs", "", "", "A"]
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

VARIANT_META = [
    {"key": "pure", "pill": "1. Pure Score MIDI", "accent": SLATE},
    {"key": "concert", "pill": "2. Timestral Concert Pianist", "accent": EMERALD},
]

# Schumann Traumerei bar timings
SCH_BAR_SEC = 4.0 * 60.0 / 64.0  # 3.75s at 64 BPM
SCH_BAR_LINES_PURE = [
    (0.9375 + i * SCH_BAR_SEC, f"Bar {i + 1}") for i in range(8)
] + [(0.9375 + 8 * SCH_BAR_SEC, "I")]
SCH_BAR_LINES_CONCERT = [
    (0.9375 + i * SCH_BAR_SEC, f"Bar {i + 1}" if i < 7 else "Bar 8 (rit.)") for i in range(8)
] + [(31.54, "I")]

# Satie Gymnopedie No. 1 bar timings (bars 3 to 9)
SAT_BAR_SEC = 3.0 * 60.0 / 74.0
SAT_WIN_START_BAR = 3
SAT_WIN_END_BAR = 9
SAT_WIN_START_SEC = (SAT_WIN_START_BAR - 1) * SAT_BAR_SEC
SAT_WIN_MUSIC_SEC = (SAT_WIN_END_BAR - SAT_WIN_START_BAR + 1) * SAT_BAR_SEC
SAT_CHORDS = [
    (0 * SAT_BAR_SEC, "Bar 3: Gmaj7"),
    (1 * SAT_BAR_SEC, "Bar 4: Dmaj7"),
    (2 * SAT_BAR_SEC, "Bar 5: Gmaj7"),
    (3 * SAT_BAR_SEC, "Bar 6: Dmaj7"),
    (4 * SAT_BAR_SEC, "Bar 7: Gmaj7"),
    (5 * SAT_BAR_SEC, "Bar 8: Dmaj7"),
    (6 * SAT_BAR_SEC, "Bar 9: Gmaj7"),
]


def load_font(size: int, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    if mono:
        candidates = ["/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Monaco.ttf"]
    elif bold:
        candidates = [
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        ]
    else:
        candidates = [
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
        ]
    for path in candidates:
        if Path(path).exists():
            try:
                idx = 1 if (bold and path.endswith("HelveticaNeue.ttc")) else 0
                return ImageFont.truetype(path, size=size, index=idx)
            except Exception:
                try:
                    return ImageFont.truetype(path, size=size)
                except Exception:
                    continue
    return ImageFont.load_default()


def make_fonts() -> dict[str, ImageFont.FreeTypeFont]:
    return {
        "h1": load_font(42, bold=True),
        "h2": load_font(24, bold=True),
        "sub": load_font(21, bold=False),
        "pill": load_font(15, bold=True),
        "body": load_font(16, bold=False),
        "mono": load_font(14, mono=True),
        "mono_sm": load_font(12, mono=True),
    }


def midi_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def build_pure_midi_variant(score: ScoreIR, fixed_bpm: float, out_midi_path: Path) -> dict[str, Any]:
    """Export a raw quantized score MIDI with flat velocity 64, no pedal, no voicing, and no rubato."""
    part = score.parts[0]
    unrolled = unroll_part_measures(part.measures)
    play_notes, _ = build_play_notes(part, unrolled)

    raw_notes: list[RealizedNote] = []
    skip_ids: set[str] = set()
    arp_groups: dict[tuple[str, int, Any], list] = {}
    for pn in play_notes:
        if "arpeggio" in pn.ornaments:
            arp_groups.setdefault((pn.voice, pn.staff, pn.onset), []).append(pn)

    for pn in play_notes:
        if pn.id in skip_ids:
            continue
        grace_evs, main_on, main_dur = expand_graces(pn.onset, pn.duration, pn.graces)
        for g_midi, g_on, g_dur, _ in grace_evs:
            t_on = max(0, int(round(float(g_on) * PPQ)))
            t_off = max(t_on + 12, int(round(float(g_on + g_dur) * PPQ)))
            raw_notes.append(RealizedNote(tick_on=t_on, tick_off=t_off, channel=0, pitch=int(g_midi), velocity=64))

        arp_key = (pn.voice, pn.staff, pn.onset)
        if arp_key in arp_groups and len(arp_groups[arp_key]) > 1:
            group = arp_groups[arp_key]
            for other in group:
                skip_ids.add(other.id)
            for s_midi, s_on, s_dur in expand_arpeggio([g.pitch for g in group], main_on, main_dur):
                t_on = max(0, int(round(float(s_on) * PPQ)))
                t_off = max(t_on + 12, int(round(float(s_on + s_dur) * PPQ * 0.95)))
                raw_notes.append(RealizedNote(tick_on=t_on, tick_off=t_off, channel=0, pitch=int(s_midi), velocity=64))
            continue

        if "trill" in pn.ornaments:
            orn_evs = expand_trill(pn.pitch.midi, main_on, main_dur, pn.key_fifths, fixed_bpm)
        elif "turn" in pn.ornaments:
            orn_evs = expand_turn(pn.pitch.midi, main_on, main_dur, pn.key_fifths, inverted=False)
        elif "inverted_turn" in pn.ornaments:
            orn_evs = expand_turn(pn.pitch.midi, main_on, main_dur, pn.key_fifths, inverted=True)
        elif "mordent" in pn.ornaments:
            orn_evs = expand_mordent(pn.pitch.midi, main_on, main_dur, pn.key_fifths, inverted=False)
        elif "inverted_mordent" in pn.ornaments:
            orn_evs = expand_mordent(pn.pitch.midi, main_on, main_dur, pn.key_fifths, inverted=True)
        else:
            orn_evs = [(pn.pitch.midi, main_on, main_dur)]

        for o_midi, o_on, o_dur in orn_evs:
            t_on = max(0, int(round(float(o_on) * PPQ)))
            t_off = max(t_on + 12, int(round(float(o_on + o_dur) * PPQ * 0.95)))
            raw_notes.append(RealizedNote(tick_on=t_on, tick_off=t_off, channel=0, pitch=int(o_midi), velocity=64))

    # Deduplicate exact simultaneous unison pitches so one key does not double fire artificially
    raw_notes.sort(key=lambda n: (n.tick_on, n.pitch, -n.tick_off))
    deduped: list[RealizedNote] = []
    for note in raw_notes:
        merged = False
        for prev in reversed(deduped):
            if note.tick_on - prev.tick_on > 24:
                break
            if prev.pitch == note.pitch and prev.channel == note.channel:
                prev.tick_off = max(prev.tick_off, note.tick_off)
                merged = True
                break
        if not merged:
            deduped.append(note)

    total_ticks = max((n.tick_off for n in deduped), default=0)
    sec_per_tick = (60.0 / fixed_bpm) / float(PPQ)
    duration_s = total_ticks * sec_per_tick

    time_sigs = []
    key_sigs = []
    last_ts = None
    last_ks = None
    for um in unrolled:
        tick = max(0, int(round(float(um.global_start) * PPQ)))
        ts_pair = (um.time_signature.numerator, um.time_signature.denominator)
        if ts_pair != last_ts:
            time_sigs.append((tick, ts_pair[0], ts_pair[1]))
            last_ts = ts_pair
        ks_pair = (max(-7, min(7, um.key_signature.fifths)), 1 if um.key_signature.mode.lower() == "minor" else 0)
        if ks_pair != last_ks:
            key_sigs.append((tick, ks_pair[0], ks_pair[1]))
            last_ks = ks_pair

    track = RealizedTrack(
        name=part.name,
        channel=0,
        program=0,
        profile_name="piano",
        notes=deduped,
        ccs=[],
        lyrics=[],
    )
    perf = RealizedPerformance(
        title=score.title,
        ppq=PPQ,
        total_ticks=total_ticks,
        duration_seconds=duration_s,
        tempo_events=[(0, fixed_bpm)],
        time_sigs=time_sigs or [(0, 4, 4)],
        key_sigs=key_sigs or [(0, 0, 0)],
        markers=[],
        tracks=[track],
    )
    out_midi_path.parent.mkdir(parents=True, exist_ok=True)
    mid_bytes = write_midi(perf, out_midi_path)
    info = parse_midi(mid_bytes)
    issues = verify_midi(info)
    if issues:
        raise RuntimeError(f"Pure MIDI verify failed for {out_midi_path.name}: {issues}")

    notes_list = [
        [round(n.tick_on * sec_per_tick, 4), round(n.tick_off * sec_per_tick, 4), int(n.pitch), 64, 0, ""]
        for n in deduped
    ]
    print(f"Wrote {out_midi_path.name}: {len(notes_list)} notes, dur={duration_s:.3f}s, vel=64 flat, bpm={fixed_bpm:.1f}, cc64=0")
    return {
        "duration": round(duration_s, 3),
        "total_notes": len(notes_list),
        "uniq_vel": 1,
        "vel_min": 64,
        "vel_max": 64,
        "cc11_count": 0,
        "cc64_count": 0,
        "bpm_min": round(fixed_bpm, 1),
        "bpm_max": round(fixed_bpm, 1),
        "max_dt_ms": 0.0,
        "notes": notes_list,
        "cc11": [],
        "cc64": [],
    }


def salamander_sample(midi: int, velocity: int) -> tuple[str, float, float]:
    root = max(21, min(108, 21 + round((midi - 21) / 3) * 3))
    dynamic = max(0.01, min(1.0, velocity / 127.0))
    layer = min(SALAMANDER_LAYERS, key=lambda c: abs(c / 16.0 - dynamic))
    pitch = SALAMANDER_PITCHES[root % 12]
    fname = f"{pitch}{root // 12 - 1}v{layer}.mp3"
    rate = 2.0 ** ((midi - root) / 12.0)
    gain = min(1.35, dynamic / (layer / 16.0))
    return fname, rate, gain


def decode_mp3_stereo(path: Path) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(SR), "pipe:1"]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2)


def pedal_release_time(cc64: list[list[float]], t_off: float, max_end: float) -> float:
    if not cc64:
        return t_off
    down = False
    for t_c, val in cc64:
        if t_c <= t_off + 0.005:
            down = val >= 64
        else:
            if not down:
                return t_off
            if val < 64:
                return min(max_end, t_c)
    return min(max_end, t_off + 2.5) if down else t_off


def render_clip_audio(
    notes: list[list[Any]],
    cc64: list[list[float]],
    sample_cache: dict[str, np.ndarray],
    clip_sec: float,
) -> np.ndarray:
    n_samples = int(round(clip_sec * SR))
    buf = np.zeros((n_samples, 2), dtype=np.float32)
    max_end = clip_sec - 0.25

    for t_on_raw, t_off_raw, midi, vel, _, _ in notes:
        t_on = max(0.0, float(t_on_raw))
        t_off = max(t_on + 0.06, float(t_off_raw))
        sus_off = pedal_release_time(cc64, t_off, max_end)
        dur = max(0.06, sus_off - t_on)
        fname, rate, gain = salamander_sample(int(midi), int(vel))
        if fname not in sample_cache:
            sample_cache[fname] = decode_mp3_stereo(SALAMANDER_DIR / fname)
        src = sample_cache[fname]

        release_sec = 0.45 + max(0.0, (60.0 - float(midi)) / 39.0) * 0.28
        total_sec = dur + release_sec
        out_len = min(int(round(total_sec * SR)), n_samples - int(round(t_on * SR)))
        if out_len <= 16:
            continue

        pos = np.arange(out_len, dtype=np.float32) * float(rate)
        valid_len = int(np.searchsorted(pos, float(src.shape[0] - 1), side="left"))
        if valid_len <= 16:
            continue
        pos = pos[:valid_len]
        idx0 = pos.astype(np.int32)
        frac = (pos - idx0)[:, None]
        seg = src[idx0] * (1.0 - frac) + src[idx0 + 1] * frac

        env = np.ones(valid_len, dtype=np.float32) * float(gain * 0.36)
        atk_n = min(valid_len, max(1, int(round(0.002 * SR))))
        env[:atk_n] *= np.linspace(0.0, 1.0, atk_n, dtype=np.float32)
        rel_start_n = int(round(dur * SR))
        if rel_start_n < valid_len:
            rel_t = np.arange(valid_len - rel_start_n, dtype=np.float32) / float(SR)
            env[rel_start_n:] *= np.exp(-5.0 * rel_t / float(release_sec))

        start_n = int(round(t_on * SR))
        buf[start_n:start_n + valid_len] += seg * env[:, None]

    fade_n = int(round(0.85 * SR))
    buf[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[:, None]
    return buf


def match_active_rms(buf: np.ndarray, target_rms: float = 0.095) -> np.ndarray:
    """Scale a stereo clip to a consistent active RMS so loud flat chords do not skew A/B perception."""
    mono_abs = np.max(np.abs(buf), axis=1)
    active = buf[mono_abs > 0.005]
    if active.size == 0:
        return buf
    cur_rms = float(np.sqrt(np.mean(active.astype(np.float64) ** 2)))
    if cur_rms < 1e-6:
        return buf
    scale = min(4.0, target_rms / cur_rms)
    return buf * np.float32(scale)


def apply_master_limiter(buf: np.ndarray) -> np.ndarray:
    tanh_denom = math.tanh(1.15)
    soft = np.tanh(buf * 1.15) / tanh_denom
    peak = float(np.max(np.abs(soft)))
    if peak > 0.88:
        soft = soft * np.float32(0.88 / peak)
    return soft.astype(np.float32)


def save_mp3_from_f32(arr: np.ndarray, out_path: Path) -> None:
    pcm16 = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "s16le", "-ar", str(SR), "-ac", "2", "-i", "pipe:0",
        "-c:a", "libmp3lame", "-b:a", "192k", str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    proc.stdin.write(pcm16.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg MP3 encode failed: {rc}")


def slice_schumann(variant: dict[str, Any], base_notes: list[list[Any]]) -> tuple[list[list[Any]], list[list[float]], float]:
    idxs = [i for i, bn in enumerate(base_notes) if bn[0] < 31.65]
    last_on = float(variant["notes"][idxs[-1]][0]) if idxs else 31.54
    win_end = max(32.85, last_on + 1.35)
    notes = [[n[0], min(n[1], win_end), n[2], n[3], n[4], n[5]] for i in idxs for n in (variant["notes"][i],)]
    cc64 = [[tc, int(val)] for tc, val in sorted(variant.get("cc64", []), key=lambda x: x[0]) if tc <= win_end]
    return notes, cc64, win_end


def slice_satie(variant: dict[str, Any], base_notes: list[list[Any]]) -> tuple[list[list[Any]], list[list[float]], float]:
    win_end_base = SAT_WIN_START_SEC + SAT_WIN_MUSIC_SEC
    idxs = [i for i, bn in enumerate(base_notes) if SAT_WIN_START_SEC - 0.04 <= bn[0] < win_end_base - 0.04]
    next_idx = idxs[-1] + 1
    win_t0 = float(variant["notes"][idxs[0]][0])
    if next_idx < len(variant["notes"]):
        win_span = max(SAT_WIN_MUSIC_SEC - 1.5, float(variant["notes"][next_idx][0]) - win_t0)
    else:
        win_span = SAT_WIN_MUSIC_SEC
    notes = []
    for i in idxs:
        n = variant["notes"][i]
        notes.append([n[0] - win_t0, min(n[1], win_t0 + win_span + 0.6) - win_t0, n[2], n[3], n[4], n[5]])
    cc64 = []
    prev_val = 0
    for tc, val in sorted(variant.get("cc64", []), key=lambda x: x[0]):
        if tc < win_t0 - 0.01:
            prev_val = int(val)
        elif tc <= win_t0 + win_span + 0.6:
            cc64.append([tc - win_t0, int(val)])
    if prev_val >= 64:
        cc64.insert(0, [0.0, 127])
    return notes, cc64, win_span


def compute_stats(notes: list[list[Any]], ref_notes: list[list[Any]] | None, v: dict[str, Any], mel_thresh: int) -> dict[str, Any]:
    vels = [int(n[3]) for n in notes]
    mel_v = [int(n[3]) for n in notes if int(n[2]) >= mel_thresh]
    acc_v = [int(n[3]) for n in notes if int(n[2]) < mel_thresh]
    diff = (sum(mel_v) / len(mel_v) - sum(acc_v) / len(acc_v)) if (mel_v and acc_v) else 0.0
    m_vel = sum(vels) / len(vels)
    std_vel = math.sqrt(sum((x - m_vel) ** 2 for x in vels) / len(vels))
    max_dt = 0.0
    if ref_notes is not None and len(ref_notes) == len(notes):
        max_dt = max(abs(a[0] - b[0]) * 1000.0 for a, b in zip(notes, ref_notes))
    return {
        "total_notes": len(notes),
        "vel_min": min(vels),
        "vel_max": max(vels),
        "vel_std": std_vel,
        "uniq_vel": len(set(vels)),
        "hi_lo": diff,
        "max_dt": max_dt,
        "bpm_min": v["bpm_min"],
        "bpm_max": v["bpm_max"],
        "cc64_count": v.get("cc64_count", len(v.get("cc64", []))),
        "cc11_count": v.get("cc11_count", 0),
        "duration": v["duration"],
    }


def draw_main_intro(fonts: dict[str, ImageFont.FreeTypeFont]) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([64, 88, W - 64, H - 88], radius=22, fill=CARD, outline=BORDER, width=2)
    draw.text((W // 2, 218), "Pure Score MIDI vs Timestral Concert Pianist", font=fonts["h1"], fill=TEXT_FG, anchor="mm")
    draw.text(
        (W // 2, 286),
        "Schumann Traumerei and Satie Gymnopedie No. 1",
        font=fonts["sub"],
        fill=(186, 198, 218),
        anchor="mm",
    )
    pill_w = 308
    pill_gap = 28
    total_w = 2 * pill_w + pill_gap
    px = (W - total_w) // 2
    for meta in VARIANT_META:
        col = meta["accent"]
        draw.rounded_rectangle([px, 368, px + pill_w, 418], radius=10, fill=(28, 33, 45), outline=col, width=2)
        draw.text((px + pill_w // 2, 393), meta["pill"], font=fonts["pill"], fill=col, anchor="mm")
        px += pill_w + pill_gap
    draw.text(
        (W // 2, 492),
        "Part 1: Schumann Traumerei (bars 1 to 8)   |   Part 2: Satie Gymnopedie No. 1 (bars 3 to 9)",
        font=fonts["body"],
        fill=TEXT_MUTED,
        anchor="mm",
    )
    draw.text(
        (W // 2, 532),
        "Identical Yamaha C5 Salamander piano and concert hall reverb (loudness matched)",
        font=fonts["mono"],
        fill=(110, 128, 152),
        anchor="mm",
    )
    return img


def draw_transition(
    fonts: dict[str, ImageFont.FreeTypeFont],
    part_title: str,
    variant_label: str,
    subtitle: str,
    accent: tuple[int, int, int],
) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([140, 200, W - 140, H - 200], radius=20, fill=CARD, outline=accent, width=3)
    draw.text((W // 2, 294), part_title, font=fonts["body"], fill=TEXT_MUTED, anchor="mm")
    draw.text((W // 2, 356), variant_label, font=fonts["h2"], fill=TEXT_FG, anchor="mm")
    draw.text((W // 2, 412), subtitle, font=fonts["body"], fill=accent, anchor="mm")
    return img


def draw_variant_base(
    fonts: dict[str, ImageFont.FreeTypeFont],
    part_badge: str,
    title: str,
    desc: str,
    variant_key: str,
    accent: tuple[int, int, int],
    win_notes: list[list[Any]],
    cc64: list[list[float]],
    bar_lines: list[tuple[float, str]],
    p_lo: int,
    p_hi: int,
    p_ticks: tuple[int, ...],
    stats_w: dict[str, Any],
    win_span: float,
    window_label: str,
    bpm_label: str,
) -> tuple[Image.Image, dict[str, float]]:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    px = 36
    pill_w = 290
    for meta in VARIANT_META:
        active = meta["key"] == variant_key
        fill = (32, 38, 52) if active else (20, 24, 32)
        outline = meta["accent"] if active else BORDER
        tcol = meta["accent"] if active else TEXT_MUTED
        draw.rounded_rectangle([px, 20, px + pill_w, 58], radius=9, fill=fill, outline=outline, width=2 if active else 1)
        draw.text((px + pill_w // 2, 39), meta["pill"], font=fonts["pill"], fill=tcol, anchor="mm")
        px += pill_w + 14

    draw.rounded_rectangle([W - 336, 20, W - 36, 58], radius=9, fill=(24, 29, 40), outline=BORDER, width=1)
    draw.text((W - 186, 39), part_badge, font=fonts["mono_sm"], fill=(203, 213, 225), anchor="mm")

    draw.text((36, 82), title, font=fonts["h2"], fill=TEXT_FG, anchor="lm")
    draw.text((W - 36, 82), desc, font=fonts["mono_sm"], fill=accent, anchor="rm")

    x0, x1 = 76, W - 36
    pw = x1 - x0
    t_max = win_span + 0.45
    pr_y0, pr_y1 = 108, 382
    vel_y0, vel_y1 = 406, 584
    ped_y0, ped_y1 = 602, 646

    def x_of(t_s: float) -> float:
        return x0 + (max(0.0, min(t_max, t_s)) / t_max) * pw

    draw.rounded_rectangle([x0, pr_y0, x1, pr_y1], radius=10, fill=CARD, outline=BORDER, width=1)
    draw.rounded_rectangle([x0, vel_y0, x1, vel_y1], radius=10, fill=CARD, outline=BORDER, width=1)
    draw.rounded_rectangle([x0, ped_y0, x1, ped_y1], radius=8, fill=CARD, outline=BORDER, width=1)

    for s_t, ch_lbl in bar_lines:
        bx = x_of(s_t)
        draw.line([(bx, pr_y0), (bx, pr_y1)], fill=(60, 68, 86), width=1)
        draw.line([(bx, vel_y0), (bx, vel_y1)], fill=(60, 68, 86), width=1)
        draw.line([(bx, ped_y0), (bx, ped_y1)], fill=(60, 68, 86), width=1)
        draw.text((bx + 6, pr_y0 + 16), ch_lbl, font=fonts["mono_sm"], fill=(190, 202, 220), anchor="lm")

    for midi in p_ticks:
        frac = (midi - p_lo) / float(p_hi - p_lo)
        py = pr_y1 - 14 - frac * (pr_y1 - pr_y0 - 44)
        draw.line([(x0 + 1, py), (x1 - 1, py)], fill=GRID_LINE, width=1)
        draw.text((x0 - 10, py), midi_name(midi), font=fonts["mono_sm"], fill=TEXT_MUTED, anchor="rm")

    v_lo, v_hi = 18, 90
    for gv in (25, 40, 55, 70, 85):
        frac = (gv - v_lo) / float(v_hi - v_lo)
        vy = vel_y1 - 16 - frac * (vel_y1 - vel_y0 - 32)
        draw.line([(x0 + 1, vy), (x1 - 1, vy)], fill=GRID_LINE, width=1)
        draw.text((x0 - 10, vy), str(gv), font=fonts["mono_sm"], fill=TEXT_MUTED, anchor="rm")

    if variant_key == "concert":
        ref_y = vel_y1 - 16 - ((64 - v_lo) / float(v_hi - v_lo)) * (vel_y1 - vel_y0 - 32)
        for dx in range(x0 + 8, x1 - 8, 12):
            draw.line([(dx, ref_y), (min(dx + 6, x1 - 8), ref_y)], fill=(90, 102, 122), width=1)
        draw.text((x0 + 10, vel_y0 + 14), "Note Velocity (dashed line = flat 64 pure MIDI)", font=fonts["mono_sm"], fill=TEXT_MUTED, anchor="lm")
    else:
        draw.text((x0 + 10, vel_y0 + 14), "Note Velocity (every note fixed at 64)", font=fonts["mono_sm"], fill=TEXT_MUTED, anchor="lm")

    draw.text((x0 - 10, (ped_y0 + ped_y1) // 2), "CC64", font=fonts["mono_sm"], fill=TEXT_MUTED, anchor="rm")
    if not cc64:
        draw.text(((x0 + x1) // 2, (ped_y0 + ped_y1) // 2), "No sustain pedal (raw quantized score)", font=fonts["mono_sm"], fill=(116, 128, 148), anchor="mm")
    else:
        pedal_down = False
        seg_start = 0.0
        for tc, val in cc64:
            if tc > t_max:
                break
            if val >= 64 and not pedal_down:
                pedal_down = True
                seg_start = max(0.0, tc)
            elif val < 64 and pedal_down:
                pedal_down = False
                sx0, sx1 = x_of(seg_start), x_of(tc)
                if sx1 > sx0 + 2:
                    draw.rounded_rectangle([sx0, ped_y0 + 8, sx1, ped_y1 - 8], radius=4, fill=(24, 112, 62), outline=EMERALD, width=1)
        if pedal_down:
            sx0, sx1 = x_of(seg_start), x_of(win_span)
            if sx1 > sx0 + 2:
                draw.rounded_rectangle([sx0, ped_y0 + 8, sx1, ped_y1 - 8], radius=4, fill=(24, 112, 62), outline=EMERALD, width=1)

    for t_on, t_off, midi, vel, _, _ in win_notes:
        nx0 = x_of(t_on)
        nx1 = max(nx0 + 4, x_of(t_off))
        frac = (midi - p_lo) / float(p_hi - p_lo)
        ny = pr_y1 - 14 - frac * (pr_y1 - pr_y0 - 44)
        v_norm = max(0.32, min(1.0, (vel - 30) / 54.0))
        fill_c = tuple(int(c * (0.42 + 0.48 * v_norm)) for c in accent)
        draw.rounded_rectangle([nx0, ny - 4, nx1, ny + 4], radius=2, fill=fill_c, outline=accent, width=1)

    for t_on, _, _, vel, _, _ in win_notes:
        vx = x_of(t_on)
        frac = (vel - v_lo) / float(v_hi - v_lo)
        vy = vel_y1 - 16 - max(0.0, min(1.0, frac)) * (vel_y1 - vel_y0 - 32)
        draw.line([(vx, vel_y1 - 16), (vx, vy)], fill=tuple(int(c * 0.45) for c in accent), width=2)
        draw.ellipse([vx - 3.5, vy - 3.5, vx + 3.5, vy + 3.5], fill=accent)

    if stats_w["uniq_vel"] == 1:
        vel_txt = f"Vel fixed at {stats_w['vel_min']}"
    else:
        vel_txt = f"Vel {stats_w['vel_min']} to {stats_w['vel_max']} ({stats_w['uniq_vel']} unique)"
    footer = f"{window_label}:  {vel_txt}   |   Melody vs Acc {stats_w['hi_lo']:+.1f}   |   {bpm_label}"
    draw.text((36, 682), footer, font=fonts["mono"], fill=(203, 213, 225), anchor="lm")

    geom = {
        "x0": float(x0),
        "pw": float(pw),
        "t_max": float(t_max),
        "pr_y0": float(pr_y0),
        "pr_y1": float(pr_y1),
        "ped_y1": float(ped_y1),
        "p_lo": float(p_lo),
        "p_hi": float(p_hi),
    }
    return img, geom


def draw_outro(
    fonts: dict[str, ImageFont.FreeTypeFont],
    sch_pure: dict[str, Any],
    sch_con: dict[str, Any],
    sat_pure: dict[str, Any],
    sat_con: dict[str, Any],
) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([48, 44, W - 48, H - 44], radius=20, fill=CARD, outline=BORDER, width=2)
    draw.text((W // 2, 92), "Summary: Pure Score MIDI vs Timestral Concert Pianist", font=fonts["h2"], fill=TEXT_FG, anchor="mm")
    draw.text(
        (W // 2, 128),
        "Full piece metrics rendered through identical Yamaha C5 Salamander piano and concert hall reverb",
        font=fonts["body"],
        fill=TEXT_MUTED,
        anchor="mm",
    )

    cols_x = [74, 344, 574, 804, 1024]
    headers = ["Metric", "Traumerei Pure", "Traumerei Concert", "Satie Pure", "Satie Concert"]
    h_cols = [TEXT_MUTED, SLATE, EMERALD, SLATE, EMERALD]
    y_hdr = 186
    draw.rectangle([62, y_hdr - 18, W - 62, y_hdr + 26], fill=(30, 36, 48))
    for cx, title, col in zip(cols_x, headers, h_cols):
        draw.text((cx, y_hdr + 4), title, font=fonts["pill"], fill=col, anchor="lm")

    rows = [
        ("Notes", str(sch_pure["total_notes"]), str(sch_con["total_notes"]), str(sat_pure["total_notes"]), str(sat_con["total_notes"])),
        ("Velocity range", "64 flat", f"{sch_con['vel_min']} to {sch_con['vel_max']}", "64 flat", f"{sat_con['vel_min']} to {sat_con['vel_max']}"),
        ("Unique velocities", "1", str(sch_con["uniq_vel"]), "1", str(sat_con["uniq_vel"])),
        ("Melody vs Acc", f"{sch_pure['hi_lo']:+.1f}", f"{sch_con['hi_lo']:+.1f}", f"{sat_pure['hi_lo']:+.1f}", f"{sat_con['hi_lo']:+.1f}"),
        ("Tempo (BPM)", f"{sch_pure['bpm_min']:.1f} fixed", f"{sch_con['bpm_min']:.1f} to {sch_con['bpm_max']:.1f}", f"{sat_pure['bpm_min']:.1f} fixed", f"{sat_con['bpm_min']:.1f} to {sat_con['bpm_max']:.1f}"),
        ("Sustain CC64", "0 events", f"{sch_con['cc64_count']} events", "0 events", f"{sat_con['cc64_count']} events"),
        ("Duration (full)", f"{sch_pure['duration']:.2f}s", f"{sch_con['duration']:.2f}s", f"{sat_pure['duration']:.2f}s", f"{sat_con['duration']:.2f}s"),
    ]
    for idx, row in enumerate(rows):
        ry = 248 + idx * 52
        if idx % 2 == 1:
            draw.rectangle([62, ry - 18, W - 62, ry + 26], fill=(20, 24, 32))
        for c_i, (cx, val) in enumerate(zip(cols_x, row)):
            fnt = fonts["pill"] if c_i == 0 else fonts["mono"]
            col = TEXT_FG if c_i == 0 else (EMERALD if c_i in (2, 4) else (200, 210, 224))
            draw.text((cx, ry + 4), val, font=fnt, fill=col, anchor="lm")

    draw.text(
        (W // 2, 636),
        "Timestral Concert Pianist combines deterministic sheet2midi voicing and CC64 pedal with ASAP fine tuned Timestral 5M",
        font=fonts["mono_sm"],
        fill=TEXT_MUTED,
        anchor="mm",
    )
    return img


def render_clip_frames(
    write_frame,
    base_img: Image.Image,
    geom: dict[str, float],
    notes: list[list[Any]],
    accent: tuple[int, int, int],
    clip_sec: float,
    fonts: dict[str, ImageFont.FreeTypeFont],
) -> None:
    clip_frames = int(round(clip_sec * FPS))
    x0, pw, t_max = geom["x0"], geom["pw"], geom["t_max"]
    pr_y0, pr_y1, ped_y1 = geom["pr_y0"], geom["pr_y1"], geom["ped_y1"]
    p_lo, p_hi = geom["p_lo"], geom["p_hi"]
    for f_i in range(clip_frames):
        t_now = f_i / float(FPS)
        frame = base_img.copy()
        d = ImageDraw.Draw(frame)
        for t_on, t_off, midi, _, _, _ in notes:
            if t_on <= t_now <= t_off + 0.05:
                nx0 = x0 + (max(0.0, min(t_max, t_on)) / t_max) * pw
                nx1 = max(nx0 + 5, x0 + (max(0.0, min(t_max, t_off)) / t_max) * pw)
                frac = (midi - p_lo) / (p_hi - p_lo)
                ny = pr_y1 - 14 - frac * (pr_y1 - pr_y0 - 44)
                d.rounded_rectangle([nx0 - 1, ny - 5, nx1 + 1, ny + 5], radius=3, fill=(255, 255, 255), outline=accent, width=2)
        px = x0 + (max(0.0, min(t_max, t_now)) / t_max) * pw
        d.line([(px, pr_y0), (px, ped_y1)], fill=(255, 255, 255), width=2)
        d.text((W - 36, 682), f"{min(t_now, clip_sec):4.1f}s / {clip_sec:.1f}s", font=fonts["mono"], fill=accent, anchor="rm")
        write_frame(frame)


def main() -> None:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    MIDI_DIR.mkdir(parents=True, exist_ok=True)

    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    trm_base_full = data["traumerei"]["variants"]["baseline"]["notes"]
    trm_con_full = data["traumerei"]["variants"]["finetuned_concert"]
    sat_base_full = data["satie_gym1"]["variants"]["baseline"]["notes"]
    sat_con_full = data["satie_gym1"]["variants"]["finetuned_concert"]

    # Build honest Pure Score MIDI exports directly from score fixtures
    trm_score = load_musicxml(EXAMPLES_DIR / "schumann_traumerei.musicxml")
    trm_pure_full = build_pure_midi_variant(trm_score, 64.0, MIDI_DIR / "traumerei_pure_midi.mid")
    sat_score = ScoreIR.load_json(EXAMPLES_DIR / "satie_gymnopedie_1.json")
    sat_pure_full = build_pure_midi_variant(sat_score, 74.0, MIDI_DIR / "satie_gym1_pure_midi.mid")

    if len(trm_pure_full["notes"]) != len(trm_base_full):
        raise RuntimeError(f"Träumerei note count mismatch: pure={len(trm_pure_full['notes'])} vs baseline={len(trm_base_full)}")
    if len(sat_pure_full["notes"]) != len(sat_base_full):
        raise RuntimeError(f"Satie note count mismatch: pure={len(sat_pure_full['notes'])} vs baseline={len(sat_base_full)}")

    # Slice excerpts with matched note indices
    trm_pure_n, trm_pure_cc, trm_pure_span = slice_schumann(trm_pure_full, trm_base_full)
    trm_con_n, trm_con_cc, trm_con_span = slice_schumann(trm_con_full, trm_base_full)
    sch_span = max(trm_pure_span, trm_con_span)
    sch_clip_sec = max(33.4, sch_span + 0.6)

    sat_pure_n, sat_pure_cc, sat_pure_span = slice_satie(sat_pure_full, sat_base_full)
    sat_con_n, sat_con_cc, sat_con_span = slice_satie(sat_con_full, sat_base_full)
    sat_span = max(sat_pure_span, sat_con_span, SAT_WIN_MUSIC_SEC)
    sat_clip_sec = max(18.8, sat_span + 1.1)

    sample_cache: dict[str, np.ndarray] = {}
    raw_clips = [
        render_clip_audio(trm_pure_n, trm_pure_cc, sample_cache, sch_clip_sec),
        render_clip_audio(trm_con_n, trm_con_cc, sample_cache, sch_clip_sec),
        render_clip_audio(sat_pure_n, sat_pure_cc, sample_cache, sat_clip_sec),
        render_clip_audio(sat_con_n, sat_con_cc, sample_cache, sat_clip_sec),
    ]
    print(f"Decoded {len(sample_cache)} unique Salamander samples (sch_clip_sec={sch_clip_sec:.2f}s, sat_clip_sec={sat_clip_sec:.2f}s)")

    # Apply identical concert hall reverb, active RMS loudness matching, and gentle limiter
    proc_clips: list[np.ndarray] = []
    for label, clip in zip(("sch_pure", "sch_con", "sat_pure", "sat_con"), raw_clips):
        wet = apply_concert_hall_reverb(clip, sr=SR)
        matched = match_active_rms(wet, target_rms=0.095)
        limited = apply_master_limiter(matched)
        rms_all = float(np.sqrt(np.mean(limited.astype(np.float64) ** 2)))
        peak_all = float(np.max(np.abs(limited)))
        print(f"  Audio {label:9s}: rms={rms_all:.4f}, peak={peak_all:.4f}")
        proc_clips.append(limited)

    # Save standalone pure MIDI preview MP3s (preserve existing concert MP3s)
    save_mp3_from_f32(proc_clips[0], MP3_SCHUMANN_PURE)
    save_mp3_from_f32(proc_clips[2], MP3_SATIE_PURE)

    # Build full combined soundtrack matching video segments exactly
    def sil(sec: float) -> np.ndarray:
        return np.zeros((int(round(sec * SR)), 2), dtype=np.float32)

    audio_segs = [
        sil(MAIN_INTRO_SEC),
        sil(TRANS_LONG_SEC),
        proc_clips[0],
        sil(TRANS_SHORT_SEC),
        proc_clips[1],
        sil(PART_GAP_SEC),
        proc_clips[2],
        sil(TRANS_SHORT_SEC),
        proc_clips[3],
        sil(OUTRO_SEC),
    ]
    full_audio = np.concatenate(audio_segs, axis=0)
    pcm16 = np.clip(full_audio * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(WAV_PATH), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm16.tobytes())
    print(f"Wrote combined WAV ({full_audio.shape[0] / SR:.2f}s)")

    fonts = make_fonts()
    intro_img = draw_main_intro(fonts)
    t_sch_pure = draw_transition(
        fonts,
        "Part 1 of 2: Schumann, Traumerei (Op. 15 No. 7)",
        "1. Pure Score MIDI",
        "Flat velocity 64, quantized 64 BPM grid, no voicing or sustain pedal",
        SLATE,
    )
    t_sch_con = draw_transition(
        fonts,
        "Part 1 of 2: Schumann, Traumerei (Op. 15 No. 7)",
        "2. Timestral Concert Pianist",
        "sheet2midi voicing and CC64 pedal + dual voice ASAP Timestral 5M",
        EMERALD,
    )
    t_sat_pure = draw_transition(
        fonts,
        "Part 2 of 2: Satie, Gymnopedie No. 1",
        "1. Pure Score MIDI",
        "Flat velocity 64, quantized 74 BPM grid, no voicing or sustain pedal",
        SLATE,
    )
    t_sat_con = draw_transition(
        fonts,
        "Part 2 of 2: Satie, Gymnopedie No. 1",
        "2. Timestral Concert Pianist",
        "sheet2midi voicing and CC64 pedal + dual voice ASAP Timestral 5M",
        EMERALD,
    )

    sch_pure_sw = compute_stats(trm_pure_n, None, trm_pure_full, 65)
    sch_con_sw = compute_stats(trm_con_n, trm_pure_n, trm_con_full, 65)
    sat_pure_sw = compute_stats(sat_pure_n, None, sat_pure_full, 66)
    sat_con_sw = compute_stats(sat_con_n, sat_pure_n, sat_con_full, 66)

    sch_pure_img, sch_pure_geom = draw_variant_base(
        fonts,
        "Part 1 / 2 · Schumann Traumerei",
        "Pure Score MIDI (Raw Quantized Export)",
        "Flat velocity 64, no pedal, concert hall reverb",
        "pure",
        SLATE,
        trm_pure_n,
        trm_pure_cc,
        SCH_BAR_LINES_PURE,
        36,
        84,
        (41, 48, 55, 62, 69, 77, 81),
        sch_pure_sw,
        sch_span,
        "Bars 1 to 8",
        "Tempo 64.0 BPM fixed",
    )
    sch_con_img, sch_con_geom = draw_variant_base(
        fonts,
        "Part 1 / 2 · Schumann Traumerei",
        "Timestral Concert Pianist (ASAP Dual Voice)",
        "Voicing, CC64 pedal, rubato, concert hall reverb",
        "concert",
        EMERALD,
        trm_con_n,
        trm_con_cc,
        SCH_BAR_LINES_CONCERT,
        36,
        84,
        (41, 48, 55, 62, 69, 77, 81),
        sch_con_sw,
        sch_span,
        "Bars 1 to 8",
        "Bar 8 rit. + phrase rubato",
    )
    sat_pure_img, sat_pure_geom = draw_variant_base(
        fonts,
        "Part 2 / 2 · Satie Gymnopedie No. 1",
        "Pure Score MIDI (Raw Quantized Export)",
        "Flat velocity 64, no pedal, concert hall reverb",
        "pure",
        SLATE,
        sat_pure_n,
        sat_pure_cc,
        SAT_CHORDS,
        36,
        84,
        (38, 43, 55, 62, 69, 76, 81),
        sat_pure_sw,
        sat_span,
        "Bars 3 to 9",
        "Tempo 74.0 BPM fixed",
    )
    sat_con_img, sat_con_geom = draw_variant_base(
        fonts,
        "Part 2 / 2 · Satie Gymnopedie No. 1",
        "Timestral Concert Pianist (ASAP Dual Voice)",
        "Voicing, CC64 pedal, rubato, concert hall reverb",
        "concert",
        EMERALD,
        sat_con_n,
        sat_con_cc,
        SAT_CHORDS,
        36,
        84,
        (38, 43, 55, 62, 69, 76, 81),
        sat_con_sw,
        sat_span,
        "Bars 3 to 9",
        f"Tempo {sat_con_sw['bpm_min']:.1f} to {sat_con_sw['bpm_max']:.1f} BPM",
    )

    outro_img = draw_outro(
        fonts,
        compute_stats(trm_pure_full["notes"], None, trm_pure_full, 65),
        compute_stats(trm_con_full["notes"], trm_pure_full["notes"], trm_con_full, 65),
        compute_stats(sat_pure_full["notes"], None, sat_pure_full, 66),
        compute_stats(sat_con_full["notes"], sat_pure_full["notes"], sat_con_full, 66),
    )

    ffmpeg_cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:0",
        "-i", str(WAV_PATH),
        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(MP4_PATH),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    def write_frame(img: Image.Image) -> None:
        proc.stdin.write(img.tobytes())

    def hold(img: Image.Image, sec: float) -> None:
        for _ in range(int(round(sec * FPS))):
            write_frame(img)

    hold(intro_img, MAIN_INTRO_SEC)
    hold(t_sch_pure, TRANS_LONG_SEC)
    render_clip_frames(write_frame, sch_pure_img, sch_pure_geom, trm_pure_n, SLATE, sch_clip_sec, fonts)
    hold(t_sch_con, TRANS_SHORT_SEC)
    render_clip_frames(write_frame, sch_con_img, sch_con_geom, trm_con_n, EMERALD, sch_clip_sec, fonts)
    hold(t_sat_pure, PART_GAP_SEC)
    render_clip_frames(write_frame, sat_pure_img, sat_pure_geom, sat_pure_n, SLATE, sat_clip_sec, fonts)
    hold(t_sat_con, TRANS_SHORT_SEC)
    render_clip_frames(write_frame, sat_con_img, sat_con_geom, sat_con_n, EMERALD, sat_clip_sec, fonts)
    hold(outro_img, OUTRO_SEC)

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed: {rc}")
    print(f"Wrote MP4 {MP4_PATH} ({MP4_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

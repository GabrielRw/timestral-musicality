"""Render a Mistral styled 3 step progression video (Raw MIDI -> sheet2midi Rules -> Timestral Concert Pianist).

Starts with Schumann Traumerei (pickup + bars 1 to 8) and continues with Satie Gymnopedie No. 1
(bars 3 to 9), featuring the Mistral pixel cat piano logo and both GitHub repository links.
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
VIDEO_DIR = DEMO_DIR / "video"
LOGO_PATH = REPO_DIR / "docs" / "assets" / "logo.png"
SALAMANDER_DIR = Path(os.environ.get("SALAMANDER_DIR", str(REPO_DIR / "local_audio" / "salamander")))
DATA_PATH = REPO_DIR / "results" / "trumpet_demo_data.json"

WAV_PATH = Path("/tmp/mistral_3step_audio.wav")
MP4_PATH = VIDEO_DIR / "mistral_3step_piano_showcase.mp4"

GITHUB_TIMESTRAL = "github.com/GabrielRw/timestral-musicality"
GITHUB_SHEET2MIDI = "github.com/GabrielRw/sheet2midi"

W, H = 1280, 720
FPS = 30
SR = 48000
PPQ = 960

MAIN_INTRO_SEC = 3.0
TRANS_PART1_SEC = 1.2
TRANS_PART2_SEC = 1.4
TRANS_STEP_SEC = 0.9
OUTRO_SEC = 5.0

# Mistral AI sunset palette on a warm dark studio canvas
MISTRAL_BANDS = [
    (255, 216, 0),
    (255, 175, 0),
    (255, 130, 5),
    (250, 80, 15),
    (225, 5, 0),
]
BG = (18, 14, 12)
CARD = (29, 23, 19)
CARD_ALT = (24, 19, 16)
BORDER = (66, 52, 42)
GRID_LINE = (44, 35, 29)
BAR_LINE = (86, 68, 54)
TEXT_FG = (252, 245, 234)
TEXT_MUTED = (182, 164, 144)

STONE = (178, 165, 150)
MISTRAL_AMBER = (255, 175, 0)
MISTRAL_ORANGE = (250, 80, 15)

SALAMANDER_LAYERS = [1, 4, 8, 12, 16]
SALAMANDER_PITCHES = ["C", "", "", "Ds", "", "", "Fs", "", "", "A"]
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

STEP_META: list[dict[str, Any]] = [
    {
        "key": "pure",
        "pill": "1. Raw Score MIDI",
        "title": "1. Raw Score MIDI",
        "trans_title": "1. Raw Score MIDI",
        "trans_desc": "Flat velocity 64, quantized grid, no chord voicing or sustain pedal",
        "short_desc": "Flat velocity 64, no pedal, quantized grid",
        "accent": STONE,
        "pedal_fill": (80, 68, 58),
        "pedal_outline": STONE,
    },
    {
        "key": "rules",
        "pill": "2. sheet2midi Rules",
        "title": "2. sheet2midi Deterministic Rules",
        "trans_title": "2. sheet2midi Deterministic Rules",
        "trans_desc": "Deterministic score dynamics, chord voicing, ritardando, and CC64 pedal",
        "short_desc": "Score dynamics, voicing, rit., CC64 pedal",
        "accent": MISTRAL_AMBER,
        "pedal_fill": (120, 74, 12),
        "pedal_outline": (255, 190, 40),
    },
    {
        "key": "concert",
        "pill": "3. + Timestral Concert",
        "title": "3. + Timestral 5M Concert Pianist",
        "trans_title": "3. + Timestral 5M Concert Pianist",
        "trans_desc": "Adds ASAP concert pianist rubato, micro timing, and dual voice phrasing",
        "short_desc": "ASAP rubato, dual voice phrasing (same CC64)",
        "accent": MISTRAL_ORANGE,
        "pedal_fill": (142, 48, 12),
        "pedal_outline": (255, 138, 36),
    },
]

# Schumann Traumerei bar timings
SCH_BAR_SEC = 4.0 * 60.0 / 64.0
SCH_BAR_LINES_PURE = [
    (0.9375 + i * SCH_BAR_SEC, f"Bar {i + 1}") for i in range(8)
] + [(0.9375 + 8 * SCH_BAR_SEC, "I")]
SCH_BAR_LINES_EXPR = [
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
        "h1": load_font(40, bold=True),
        "h2": load_font(23, bold=True),
        "sub": load_font(20, bold=False),
        "pill": load_font(15, bold=True),
        "body": load_font(16, bold=False),
        "mono": load_font(13, mono=True),
        "mono_sm": load_font(12, mono=True),
    }


def midi_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def draw_mistral_ribbon(draw: ImageDraw.ImageDraw) -> None:
    band_w = W // len(MISTRAL_BANDS)
    for i, color in enumerate(MISTRAL_BANDS):
        x0 = i * band_w
        x1 = W if i == len(MISTRAL_BANDS) - 1 else (i + 1) * band_w
        draw.rectangle([x0, 0, x1, 6], fill=color)


def paste_logo_card(
    img: Image.Image,
    logo_img: Image.Image,
    x: int,
    y: int,
    w: int,
    h: int,
    outline_col: tuple[int, int, int],
    radius: int = 12,
) -> None:
    resized = logo_img.resize((w, h), Image.Resampling.LANCZOS)
    mask = Image.new("L", (w, h), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=255)
    img.paste(resized, (x, y), mask)
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([x, y, x + w - 1, y + h - 1], radius=radius, outline=outline_col, width=2)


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


def compute_stats(notes: list[list[Any]], v: dict[str, Any], mel_thresh: int) -> dict[str, Any]:
    vels = [int(n[3]) for n in notes]
    mel_v = [int(n[3]) for n in notes if int(n[2]) >= mel_thresh]
    acc_v = [int(n[3]) for n in notes if int(n[2]) < mel_thresh]
    diff = (sum(mel_v) / len(mel_v) - sum(acc_v) / len(acc_v)) if (mel_v and acc_v) else 0.0
    return {
        "total_notes": len(notes),
        "vel_min": min(vels),
        "vel_max": max(vels),
        "uniq_vel": len(set(vels)),
        "hi_lo": diff,
        "bpm_min": v["bpm_min"],
        "bpm_max": v["bpm_max"],
        "cc64_count": v.get("cc64_count", len(v.get("cc64", []))),
        "duration": v["duration"],
    }


def draw_main_intro(fonts: dict[str, ImageFont.FreeTypeFont], logo_img: Image.Image) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    draw_mistral_ribbon(draw)
    draw.rounded_rectangle([48, 30, W - 48, H - 30], radius=22, fill=CARD, outline=BORDER, width=2)

    paste_logo_card(img, logo_img, (W - 544) // 2, 50, 544, 306, MISTRAL_AMBER, radius=14)
    draw = ImageDraw.Draw(img)

    draw.text((W // 2, 396), "From Raw MIDI to Concert Pianist", font=fonts["h1"], fill=TEXT_FG, anchor="mm")
    draw.text((W // 2, 438), "Schumann Traumerei and Satie Gymnopedie No. 1", font=fonts["sub"], fill=(232, 214, 194), anchor="mm")

    pill_w = 274
    pill_gap = 22
    total_w = 3 * pill_w + 2 * pill_gap
    px = (W - total_w) // 2
    for meta in STEP_META:
        col = meta["accent"]
        draw.rounded_rectangle([px, 476, px + pill_w, 522], radius=10, fill=CARD_ALT, outline=col, width=2)
        draw.text((px + pill_w // 2, 499), meta["pill"], font=fonts["pill"], fill=col, anchor="mm")
        px += pill_w + pill_gap

    draw.text(
        (W // 2, 558),
        "Identical Yamaha C5 Salamander piano and concert hall reverb (loudness matched)",
        font=fonts["body"],
        fill=TEXT_MUTED,
        anchor="mm",
    )

    badge_w = 430
    badge_gap = 28
    bx0 = (W - (2 * badge_w + badge_gap)) // 2
    draw.rounded_rectangle([bx0, 594, bx0 + badge_w, 644], radius=10, fill=CARD_ALT, outline=MISTRAL_ORANGE, width=2)
    draw.text((bx0 + badge_w // 2, 619), GITHUB_TIMESTRAL, font=fonts["pill"], fill=MISTRAL_ORANGE, anchor="mm")
    bx1 = bx0 + badge_w + badge_gap
    draw.rounded_rectangle([bx1, 594, bx1 + badge_w, 644], radius=10, fill=CARD_ALT, outline=MISTRAL_AMBER, width=2)
    draw.text((bx1 + badge_w // 2, 619), GITHUB_SHEET2MIDI, font=fonts["pill"], fill=MISTRAL_AMBER, anchor="mm")
    return img


def draw_transition(
    fonts: dict[str, ImageFont.FreeTypeFont],
    logo_img: Image.Image,
    part_label: str,
    meta: dict[str, Any],
) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    draw_mistral_ribbon(draw)
    accent = meta["accent"]
    draw.rounded_rectangle([140, 118, W - 140, H - 118], radius=22, fill=CARD, outline=accent, width=3)
    paste_logo_card(img, logo_img, (W - 192) // 2, 150, 192, 108, accent, radius=10)
    draw = ImageDraw.Draw(img)
    draw.text((W // 2, 298), part_label, font=fonts["body"], fill=TEXT_MUTED, anchor="mm")
    draw.text((W // 2, 356), meta["trans_title"], font=fonts["h1"], fill=TEXT_FG, anchor="mm")
    draw.text((W // 2, 414), meta["trans_desc"], font=fonts["body"], fill=accent, anchor="mm")
    draw.text(
        (W // 2, 548),
        f"{GITHUB_TIMESTRAL}   |   {GITHUB_SHEET2MIDI}",
        font=fonts["mono_sm"],
        fill=TEXT_MUTED,
        anchor="mm",
    )
    return img


def draw_step_base(
    fonts: dict[str, ImageFont.FreeTypeFont],
    part_badge: str,
    meta: dict[str, Any],
    win_notes: list[list[Any]],
    ref_notes: list[list[Any]] | None,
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
    draw_mistral_ribbon(draw)
    accent = meta["accent"]
    step_key = meta["key"]

    px = 36
    pill_w = 246
    for sm in STEP_META:
        active = sm["key"] == step_key
        fill = (42, 31, 24) if active else CARD_ALT
        outline = sm["accent"] if active else BORDER
        tcol = sm["accent"] if active else TEXT_MUTED
        draw.rounded_rectangle([px, 20, px + pill_w, 56], radius=9, fill=fill, outline=outline, width=2 if active else 1)
        draw.text((px + pill_w // 2, 38), sm["pill"], font=fonts["pill"], fill=tcol, anchor="mm")
        px += pill_w + 12

    draw.rounded_rectangle([916, 20, W - 36, 56], radius=9, fill=CARD_ALT, outline=BORDER, width=1)
    draw.text((1080, 38), part_badge, font=fonts["mono_sm"], fill=TEXT_FG, anchor="mm")

    draw.text((36, 82), meta["title"], font=fonts["h2"], fill=TEXT_FG, anchor="lm")
    draw.text((W - 36, 82), meta["short_desc"], font=fonts["mono_sm"], fill=accent, anchor="rm")

    x0, x1 = 76, W - 36
    pw = x1 - x0
    t_max = win_span + 0.45
    pr_y0, pr_y1 = 108, 380
    vel_y0, vel_y1 = 402, 576
    ped_y0, ped_y1 = 594, 638

    def x_of(t_s: float) -> float:
        return x0 + (max(0.0, min(t_max, t_s)) / t_max) * pw

    draw.rounded_rectangle([x0, pr_y0, x1, pr_y1], radius=10, fill=CARD, outline=BORDER, width=1)
    draw.rounded_rectangle([x0, vel_y0, x1, vel_y1], radius=10, fill=CARD, outline=BORDER, width=1)
    draw.rounded_rectangle([x0, ped_y0, x1, ped_y1], radius=8, fill=CARD, outline=BORDER, width=1)

    for s_t, ch_lbl in bar_lines:
        bx = x_of(s_t)
        draw.line([(bx, pr_y0), (bx, pr_y1)], fill=BAR_LINE, width=1)
        draw.line([(bx, vel_y0), (bx, vel_y1)], fill=BAR_LINE, width=1)
        draw.line([(bx, ped_y0), (bx, ped_y1)], fill=BAR_LINE, width=1)
        draw.text((bx + 6, pr_y0 + 16), ch_lbl, font=fonts["mono_sm"], fill=(224, 206, 186), anchor="lm")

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

    if step_key == "pure":
        draw.text((x0 + 10, vel_y0 + 14), "Note Velocity (every note fixed at 64)", font=fonts["mono_sm"], fill=TEXT_MUTED, anchor="lm")
    elif step_key == "rules":
        ref_y = vel_y1 - 16 - ((64 - v_lo) / float(v_hi - v_lo)) * (vel_y1 - vel_y0 - 32)
        for dx in range(x0 + 8, x1 - 8, 12):
            draw.line([(dx, ref_y), (min(dx + 6, x1 - 8), ref_y)], fill=(128, 108, 92), width=1)
        draw.text((x0 + 10, vel_y0 + 14), "Note Velocity (dashed line = raw MIDI 64)", font=fonts["mono_sm"], fill=TEXT_MUTED, anchor="lm")
    else:
        draw.text((x0 + 10, vel_y0 + 14), "Note Velocity (amber dots = sheet2midi Rules baseline)", font=fonts["mono_sm"], fill=TEXT_MUTED, anchor="lm")

    draw.text((x0 - 10, (ped_y0 + ped_y1) // 2), "CC64", font=fonts["mono_sm"], fill=TEXT_MUTED, anchor="rm")
    if not cc64:
        draw.text(((x0 + x1) // 2, (ped_y0 + ped_y1) // 2), "No sustain pedal (raw quantized score)", font=fonts["mono_sm"], fill=TEXT_MUTED, anchor="mm")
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
                    draw.rounded_rectangle([sx0, ped_y0 + 8, sx1, ped_y1 - 8], radius=4, fill=meta["pedal_fill"], outline=meta["pedal_outline"], width=1)
        if pedal_down:
            sx0, sx1 = x_of(seg_start), x_of(win_span)
            if sx1 > sx0 + 2:
                draw.rounded_rectangle([sx0, ped_y0 + 8, sx1, ped_y1 - 8], radius=4, fill=meta["pedal_fill"], outline=meta["pedal_outline"], width=1)

    for t_on, t_off, midi, vel, _, _ in win_notes:
        nx0 = x_of(t_on)
        nx1 = max(nx0 + 4, x_of(t_off))
        frac = (midi - p_lo) / float(p_hi - p_lo)
        ny = pr_y1 - 14 - frac * (pr_y1 - pr_y0 - 44)
        v_norm = max(0.32, min(1.0, (vel - 28) / 56.0))
        fill_c = tuple(int(c * (0.42 + 0.48 * v_norm)) for c in accent)
        draw.rounded_rectangle([nx0, ny - 4, nx1, ny + 4], radius=2, fill=fill_c, outline=accent, width=1)

    if step_key == "concert" and ref_notes is not None:
        for t_on, _, _, vel, _, _ in ref_notes:
            bx = x_of(t_on)
            frac = (vel - v_lo) / float(v_hi - v_lo)
            by = vel_y1 - 16 - max(0.0, min(1.0, frac)) * (vel_y1 - vel_y0 - 32)
            draw.ellipse([bx - 3, by - 3, bx + 3, by + 3], fill=(195, 134, 18))

    for t_on, _, _, vel, _, _ in win_notes:
        vx = x_of(t_on)
        frac = (vel - v_lo) / float(v_hi - v_lo)
        vy = vel_y1 - 16 - max(0.0, min(1.0, frac)) * (vel_y1 - vel_y0 - 32)
        draw.line([(vx, vel_y1 - 16), (vx, vy)], fill=tuple(int(c * 0.48) for c in accent), width=2)
        draw.ellipse([vx - 3.5, vy - 3.5, vx + 3.5, vy + 3.5], fill=accent)

    if stats_w["uniq_vel"] == 1:
        vel_txt = f"Vel fixed {stats_w['vel_min']}"
    else:
        vel_txt = f"Vel {stats_w['vel_min']} to {stats_w['vel_max']} ({stats_w['uniq_vel']}u)"
    footer = f"{window_label}: {vel_txt}  |  Mel vs Acc {stats_w['hi_lo']:+.1f}  |  {bpm_label}"
    draw.text((36, 674), footer, font=fonts["mono"], fill=TEXT_FG, anchor="lm")
    draw.text((935, 674), GITHUB_TIMESTRAL, font=fonts["mono_sm"], fill=TEXT_MUTED, anchor="mm")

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
    logo_img: Image.Image,
    sch: dict[str, dict[str, Any]],
    sat: dict[str, dict[str, Any]],
) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    draw_mistral_ribbon(draw)
    draw.rounded_rectangle([40, 24, W - 40, H - 24], radius=20, fill=CARD, outline=BORDER, width=2)

    paste_logo_card(img, logo_img, 66, 46, 160, 90, MISTRAL_AMBER, radius=10)
    draw = ImageDraw.Draw(img)
    draw.text((248, 72), "3 Step Progression: Raw MIDI to Concert Pianist", font=fonts["h2"], fill=TEXT_FG, anchor="lm")
    draw.text(
        (248, 110),
        "Schumann Traumerei (468 notes) and Satie Gymnopedie No. 1 (83 notes) · Same piano, reverb, loudness",
        font=fonts["mono_sm"],
        fill=TEXT_MUTED,
        anchor="lm",
    )

    cols_x = [66, 444, 710, 976]
    headers = ["Piece / Metric", "1. Raw Score MIDI", "2. sheet2midi Rules", "3. + Timestral 5M"]
    h_cols = [TEXT_MUTED, STONE, MISTRAL_AMBER, MISTRAL_ORANGE]
    y_hdr = 178
    draw.rectangle([56, y_hdr - 18, W - 56, y_hdr + 22], fill=(40, 31, 25))
    for cx, title, col in zip(cols_x, headers, h_cols):
        draw.text((cx, y_hdr + 2), title, font=fonts["pill"], fill=col, anchor="lm")

    rows = [
        ("Traumerei · Velocity (unique)", "64 flat (1)", f"{sch['rules']['vel_min']} to {sch['rules']['vel_max']} ({sch['rules']['uniq_vel']})", f"{sch['concert']['vel_min']} to {sch['concert']['vel_max']} ({sch['concert']['uniq_vel']})"),
        ("Traumerei · Melody vs Acc", "+0.0", f"{sch['rules']['hi_lo']:+.1f}", f"{sch['concert']['hi_lo']:+.1f}"),
        ("Traumerei · Tempo (BPM)", "64.0 fixed", f"{sch['rules']['bpm_min']:.1f} to {sch['rules']['bpm_max']:.1f}", f"{sch['concert']['bpm_min']:.1f} to {sch['concert']['bpm_max']:.1f}"),
        ("Traumerei · Sustain CC64", "0 events", f"{sch['rules']['cc64_count']} events", f"{sch['concert']['cc64_count']} events (same)"),
        ("Satie · Velocity (unique)", "64 flat (1)", f"{sat['rules']['vel_min']} to {sat['rules']['vel_max']} ({sat['rules']['uniq_vel']})", f"{sat['concert']['vel_min']} to {sat['concert']['vel_max']} ({sat['concert']['uniq_vel']})"),
        ("Satie · Melody vs Acc", "+0.0", f"{sat['rules']['hi_lo']:+.1f}", f"{sat['concert']['hi_lo']:+.1f}"),
        ("Satie · Tempo (BPM)", "74.0 fixed", f"{sat['rules']['bpm_min']:.1f} fixed", f"{sat['concert']['bpm_min']:.1f} to {sat['concert']['bpm_max']:.1f}"),
        ("Satie · Sustain CC64", "0 events", f"{sat['rules']['cc64_count']} events", f"{sat['concert']['cc64_count']} events (same)"),
    ]
    for idx, row in enumerate(rows):
        ry = 224 + idx * 42
        if idx % 2 == 1:
            draw.rectangle([56, ry - 16, W - 56, ry + 20], fill=CARD_ALT)
        if idx == 4:
            draw.line([(56, ry - 20), (W - 56, ry - 20)], fill=BAR_LINE, width=1)
        for c_i, (cx, val) in enumerate(zip(cols_x, row)):
            fnt = fonts["pill"] if c_i == 0 else fonts["mono"]
            if c_i == 0:
                col = TEXT_FG
            elif c_i == 3:
                col = MISTRAL_ORANGE
            elif c_i == 2:
                col = MISTRAL_AMBER
            else:
                col = (210, 196, 180)
            draw.text((cx, ry + 2), val, font=fnt, fill=col, anchor="lm")

    # Dual GitHub repo cards
    draw.rounded_rectangle([66, 592, 626, 662], radius=12, fill=CARD_ALT, outline=MISTRAL_ORANGE, width=2)
    draw.text((346, 613), "Model, checkpoints, and demos", font=fonts["mono_sm"], fill=TEXT_MUTED, anchor="mm")
    draw.text((346, 640), GITHUB_TIMESTRAL, font=fonts["pill"], fill=MISTRAL_ORANGE, anchor="mm")

    draw.rounded_rectangle([654, 592, 1214, 662], radius=12, fill=CARD_ALT, outline=MISTRAL_AMBER, width=2)
    draw.text((934, 613), "Deterministic score to MIDI engine", font=fonts["mono_sm"], fill=TEXT_MUTED, anchor="mm")
    draw.text((934, 640), GITHUB_SHEET2MIDI, font=fonts["pill"], fill=MISTRAL_AMBER, anchor="mm")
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
                d.rounded_rectangle([nx0 - 1, ny - 5, nx1 + 1, ny + 5], radius=3, fill=(255, 248, 232), outline=accent, width=2)
        px = x0 + (max(0.0, min(t_max, t_now)) / t_max) * pw
        d.line([(px, pr_y0), (px, ped_y1)], fill=(255, 248, 232), width=2)
        d.text((W - 36, 674), f"{min(t_now, clip_sec):4.1f}s / {clip_sec:.1f}s", font=fonts["mono"], fill=accent, anchor="rm")
        write_frame(frame)


def main() -> None:
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    MIDI_DIR.mkdir(parents=True, exist_ok=True)

    logo_img = Image.open(LOGO_PATH).convert("RGB")
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))

    trm_rules_full = data["traumerei"]["variants"]["baseline"]
    trm_con_full = data["traumerei"]["variants"]["finetuned_concert"]
    sat_rules_full = data["satie_gym1"]["variants"]["baseline"]
    sat_con_full = data["satie_gym1"]["variants"]["finetuned_concert"]

    trm_score = load_musicxml(EXAMPLES_DIR / "schumann_traumerei.musicxml")
    trm_pure_full = build_pure_midi_variant(trm_score, 64.0, MIDI_DIR / "traumerei_pure_midi.mid")
    sat_score = ScoreIR.load_json(EXAMPLES_DIR / "satie_gymnopedie_1.json")
    sat_pure_full = build_pure_midi_variant(sat_score, 74.0, MIDI_DIR / "satie_gym1_pure_midi.mid")

    if len(trm_pure_full["notes"]) != len(trm_rules_full["notes"]):
        raise RuntimeError(f"Traumerei note count mismatch: {len(trm_pure_full['notes'])} vs {len(trm_rules_full['notes'])}")
    if len(sat_pure_full["notes"]) != len(sat_rules_full["notes"]):
        raise RuntimeError(f"Satie note count mismatch: {len(sat_pure_full['notes'])} vs {len(sat_rules_full['notes'])}")

    trm_pure_n, trm_pure_cc, trm_pure_span = slice_schumann(trm_pure_full, trm_rules_full["notes"])
    trm_rules_n, trm_rules_cc, trm_rules_span = slice_schumann(trm_rules_full, trm_rules_full["notes"])
    trm_con_n, trm_con_cc, trm_con_span = slice_schumann(trm_con_full, trm_rules_full["notes"])
    sch_span = max(trm_pure_span, trm_rules_span, trm_con_span)
    sch_clip_sec = max(33.4, sch_span + 0.6)

    sat_pure_n, sat_pure_cc, sat_pure_span = slice_satie(sat_pure_full, sat_rules_full["notes"])
    sat_rules_n, sat_rules_cc, sat_rules_span = slice_satie(sat_rules_full, sat_rules_full["notes"])
    sat_con_n, sat_con_cc, sat_con_span = slice_satie(sat_con_full, sat_rules_full["notes"])
    sat_span = max(sat_pure_span, sat_rules_span, sat_con_span, SAT_WIN_MUSIC_SEC)
    sat_clip_sec = max(18.8, sat_span + 1.1)

    sample_cache: dict[str, np.ndarray] = {}
    clip_specs = [
        ("sch_pure", trm_pure_n, trm_pure_cc, sch_clip_sec),
        ("sch_rules", trm_rules_n, trm_rules_cc, sch_clip_sec),
        ("sch_concert", trm_con_n, trm_con_cc, sch_clip_sec),
        ("sat_pure", sat_pure_n, sat_pure_cc, sat_clip_sec),
        ("sat_rules", sat_rules_n, sat_rules_cc, sat_clip_sec),
        ("sat_concert", sat_con_n, sat_con_cc, sat_clip_sec),
    ]
    proc_clips: dict[str, np.ndarray] = {}
    for name, notes, cc64, csec in clip_specs:
        raw = render_clip_audio(notes, cc64, sample_cache, csec)
        wet = apply_concert_hall_reverb(raw, sr=SR)
        matched = match_active_rms(wet, target_rms=0.095)
        limited = apply_master_limiter(matched)
        rms_all = float(np.sqrt(np.mean(limited.astype(np.float64) ** 2)))
        peak_all = float(np.max(np.abs(limited)))
        print(f"  Audio {name:11s}: rms={rms_all:.4f}, peak={peak_all:.4f}")
        proc_clips[name] = limited
    print(f"Decoded {len(sample_cache)} unique Salamander samples (sch_clip_sec={sch_clip_sec:.2f}s, sat_clip_sec={sat_clip_sec:.2f}s)")

    def sil(sec: float) -> np.ndarray:
        return np.zeros((int(round(sec * SR)), 2), dtype=np.float32)

    audio_segs = [
        sil(MAIN_INTRO_SEC),
        sil(TRANS_PART1_SEC),
        proc_clips["sch_pure"],
        sil(TRANS_STEP_SEC),
        proc_clips["sch_rules"],
        sil(TRANS_STEP_SEC),
        proc_clips["sch_concert"],
        sil(TRANS_PART2_SEC),
        proc_clips["sat_pure"],
        sil(TRANS_STEP_SEC),
        proc_clips["sat_rules"],
        sil(TRANS_STEP_SEC),
        proc_clips["sat_concert"],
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
    intro_img = draw_main_intro(fonts, logo_img)
    p1_label = "Part 1 of 2: Schumann, Traumerei (Op. 15 No. 7)"
    p2_label = "Part 2 of 2: Satie, Gymnopedie No. 1"

    sch_trans = [draw_transition(fonts, logo_img, p1_label, sm) for sm in STEP_META]
    sat_trans = [draw_transition(fonts, logo_img, p2_label, sm) for sm in STEP_META]

    sch_bases = [
        (
            STEP_META[0],
            trm_pure_n,
            *draw_step_base(
                fonts,
                "Part 1 / 2 · Schumann Traumerei",
                STEP_META[0],
                trm_pure_n,
                None,
                trm_pure_cc,
                SCH_BAR_LINES_PURE,
                36,
                84,
                (41, 48, 55, 62, 69, 77, 81),
                compute_stats(trm_pure_n, trm_pure_full, 65),
                sch_span,
                "Bars 1 to 8",
                "64.0 BPM fixed",
            ),
        ),
        (
            STEP_META[1],
            trm_rules_n,
            *draw_step_base(
                fonts,
                "Part 1 / 2 · Schumann Traumerei",
                STEP_META[1],
                trm_rules_n,
                None,
                trm_rules_cc,
                SCH_BAR_LINES_EXPR,
                36,
                84,
                (41, 48, 55, 62, 69, 77, 81),
                compute_stats(trm_rules_n, trm_rules_full, 65),
                sch_span,
                "Bars 1 to 8",
                "Bar 8 rit.",
            ),
        ),
        (
            STEP_META[2],
            trm_con_n,
            *draw_step_base(
                fonts,
                "Part 1 / 2 · Schumann Traumerei",
                STEP_META[2],
                trm_con_n,
                trm_rules_n,
                trm_con_cc,
                SCH_BAR_LINES_EXPR,
                36,
                84,
                (41, 48, 55, 62, 69, 77, 81),
                compute_stats(trm_con_n, trm_con_full, 65),
                sch_span,
                "Bars 1 to 8",
                "Bar 8 rit. + rubato",
            ),
        ),
    ]

    sat_bases = [
        (
            STEP_META[0],
            sat_pure_n,
            *draw_step_base(
                fonts,
                "Part 2 / 2 · Satie Gymnopedie No. 1",
                STEP_META[0],
                sat_pure_n,
                None,
                sat_pure_cc,
                SAT_CHORDS,
                36,
                84,
                (38, 43, 55, 62, 69, 76, 81),
                compute_stats(sat_pure_n, sat_pure_full, 66),
                sat_span,
                "Bars 3 to 9",
                "74.0 BPM fixed",
            ),
        ),
        (
            STEP_META[1],
            sat_rules_n,
            *draw_step_base(
                fonts,
                "Part 2 / 2 · Satie Gymnopedie No. 1",
                STEP_META[1],
                sat_rules_n,
                None,
                sat_rules_cc,
                SAT_CHORDS,
                36,
                84,
                (38, 43, 55, 62, 69, 76, 81),
                compute_stats(sat_rules_n, sat_rules_full, 66),
                sat_span,
                "Bars 3 to 9",
                "74.0 BPM fixed",
            ),
        ),
        (
            STEP_META[2],
            sat_con_n,
            *draw_step_base(
                fonts,
                "Part 2 / 2 · Satie Gymnopedie No. 1",
                STEP_META[2],
                sat_con_n,
                sat_rules_n,
                sat_con_cc,
                SAT_CHORDS,
                36,
                84,
                (38, 43, 55, 62, 69, 76, 81),
                compute_stats(sat_con_n, sat_con_full, 66),
                sat_span,
                "Bars 3 to 9",
                f"{sat_con_full['bpm_min']:.1f} to {sat_con_full['bpm_max']:.1f} BPM",
            ),
        ),
    ]

    sch_full_stats = {
        "pure": compute_stats(trm_pure_full["notes"], trm_pure_full, 65),
        "rules": compute_stats(trm_rules_full["notes"], trm_rules_full, 65),
        "concert": compute_stats(trm_con_full["notes"], trm_con_full, 65),
    }
    sat_full_stats = {
        "pure": compute_stats(sat_pure_full["notes"], sat_pure_full, 66),
        "rules": compute_stats(sat_rules_full["notes"], sat_rules_full, 66),
        "concert": compute_stats(sat_con_full["notes"], sat_con_full, 66),
    }
    outro_img = draw_outro(fonts, logo_img, sch_full_stats, sat_full_stats)

    ffmpeg_cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:0",
        "-i", str(WAV_PATH),
        "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p",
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
    for i, (meta, notes, bimg, geom) in enumerate(sch_bases):
        hold(sch_trans[i], TRANS_PART1_SEC if i == 0 else TRANS_STEP_SEC)
        render_clip_frames(write_frame, bimg, geom, notes, meta["accent"], sch_clip_sec, fonts)
    for i, (meta, notes, bimg, geom) in enumerate(sat_bases):
        hold(sat_trans[i], TRANS_PART2_SEC if i == 0 else TRANS_STEP_SEC)
        render_clip_frames(write_frame, bimg, geom, notes, meta["accent"], sat_clip_sec, fonts)
    hold(outro_img, OUTRO_SEC)

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed: {rc}")
    print(f"Wrote MP4 {MP4_PATH} ({MP4_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

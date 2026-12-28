"""Render a 3 variant 1280x720 30fps Schumann Traumerei piano comparison video with Salamander audio."""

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

from piano_synth import apply_master_limiter, match_active_rms, render_piano_audio

REPO_DIR = Path(__file__).resolve().parents[1]
DEMO_DIR = REPO_DIR / "demo"
AUDIO_DIR = DEMO_DIR / "audio"
ARTIFACT_DIR = DEMO_DIR / "video"
SALAMANDER_DIR = Path(os.environ.get("SALAMANDER_DIR", str(REPO_DIR / "local_audio" / "salamander")))
DATA_PATH = REPO_DIR / "results" / "trumpet_demo_data.json"
WAV_PATH = Path("/tmp/traumerei_comparison_audio.wav")
MP3_BASE_PATH = AUDIO_DIR / "traumerei_without_timestral.mp3"
MP3_ROM_PATH = AUDIO_DIR / "traumerei_finetuned_romantic.mp3"
MP3_CON_PATH = AUDIO_DIR / "traumerei_finetuned_concert.mp3"
MP4_PATH = ARTIFACT_DIR / "schumann_traumerei_comparison.mp4"

W, H = 1280, 720
FPS = 30
SR = 48000

# Opening A section: pickup quarter (0.9375s at 64 BPM) + bars 1..8 with bar 8 rit. + bar 9 resolution chord
BAR_SEC = 4.0 * 60.0 / 64.0  # 3.75s at 64 BPM
WIN_MUSIC_SEC = 31.54
CLIP_SEC = 33.4

INTRO_SEC = 1.8
GAP_SEC = 0.7
OUTRO_SEC = 3.6

BG = (15, 18, 24)
CARD = (23, 27, 36)
BORDER = (46, 53, 68)
TEXT_FG = (238, 242, 248)
TEXT_MUTED = (148, 163, 184)
GRID_LINE = (35, 41, 54)
PEDAL_GREEN = (34, 197, 94)

SALAMANDER_LAYERS = [1, 4, 8, 12, 16]
SALAMANDER_PITCHES = ["C", "", "", "Ds", "", "", "Fs", "", "", "A"]
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

VARIANTS: list[dict[str, Any]] = [
    {
        "key": "baseline",
        "pill": "1. Without Timestral",
        "label": "Without Timestral (Rule Based Baseline)",
        "accent": (148, 163, 184),
        "pedal_desc": "Physical piano synth + deterministic CC64 pedal",
        "mp3_path": MP3_BASE_PATH,
    },
    {
        "key": "finetuned_romantic",
        "pill": "2. Synthetic FT",
        "label": "Fine Tuned Timestral 5M (Synthetic Romantic)",
        "accent": (167, 139, 250),
        "pedal_desc": "Physical piano synth + deterministic CC64 pedal",
        "mp3_path": MP3_ROM_PATH,
    },
    {
        "key": "finetuned_concert",
        "pill": "3. Concert Pianist FT",
        "label": "Fine Tuned Timestral 5M (ASAP Concert Pianists)",
        "accent": (34, 197, 94),
        "pedal_desc": "ASAP V2: half pedal, dual voice, rubato",
        "mp3_path": MP3_CON_PATH,
    },
]

# Pickup is 1 quarter (0.9375s), then bars 1..7 at 3.75s each, bar 8 rit. from 27.19s to 31.54s
BAR_LINES = [
    (0.9375 + 0 * BAR_SEC, "Bar 1"),
    (0.9375 + 1 * BAR_SEC, "Bar 2"),
    (0.9375 + 2 * BAR_SEC, "Bar 3"),
    (0.9375 + 3 * BAR_SEC, "Bar 4"),
    (0.9375 + 4 * BAR_SEC, "Bar 5"),
    (0.9375 + 5 * BAR_SEC, "Bar 6"),
    (0.9375 + 6 * BAR_SEC, "Bar 7"),
    (0.9375 + 7 * BAR_SEC, "Bar 8 (rit.)"),
    (31.54, "I"),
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


def midi_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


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


def slice_window_notes(
    variant: dict[str, Any],
    base_notes: list[list[Any]],
) -> tuple[list[list[Any]], list[list[Any]], list[list[float]], float]:
    # Include pickup + bars 1..8 + bar 9 beat 1 F major resolution chord (indices matching baseline < 31.65s)
    idxs = [i for i, bn in enumerate(base_notes) if bn[0] < 31.65]
    paired_notes: list[list[Any]] = []
    paired_base: list[list[Any]] = []
    last_on = float(variant["notes"][idxs[-1]][0]) if idxs else 31.54
    win_end = max(32.85, last_on + 1.35)
    for i in idxs:
        n = variant["notes"][i]
        bn = base_notes[i]
        paired_notes.append([n[0], min(n[1], win_end), n[2], n[3], n[4], n[5]])
        paired_base.append([bn[0], min(bn[1], win_end), bn[2], bn[3], bn[4], bn[5]])
    cc64_shifted = [[tc, int(val)] for tc, val in sorted(variant.get("cc64", []), key=lambda x: x[0]) if tc <= win_end]
    return paired_notes, paired_base, cc64_shifted, win_end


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
        t_on = max(0.0, t_on_raw)
        t_off = max(t_on + 0.06, t_off_raw)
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

    fade_n = int(round(0.95 * SR))
    buf[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[:, None]
    return buf


def _save_mp3_from_f32(arr: np.ndarray, out_path: Path) -> None:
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


def compute_stats(notes: list[list[Any]], bnotes: list[list[Any]], v: dict[str, Any]) -> dict[str, Any]:
    vels = [int(n[3]) for n in notes]
    dts = [(a[0] - b[0]) * 1000.0 for a, b in zip(notes, bnotes)]
    mel_v = [int(n[3]) for n in notes if int(n[2]) >= 65]
    acc_v = [int(n[3]) for n in notes if int(n[2]) < 65]
    diff = (sum(mel_v) / len(mel_v) - sum(acc_v) / len(acc_v)) if (mel_v and acc_v) else 0.0
    m_vel = sum(vels) / len(vels)
    std_vel = math.sqrt(sum((x - m_vel) ** 2 for x in vels) / len(vels))
    return {
        "total_notes": len(notes),
        "vel_min": min(vels),
        "vel_max": max(vels),
        "vel_std": std_vel,
        "uniq_vel": len(set(vels)),
        "hi_lo": diff,
        "dt_min": min(dts),
        "dt_max": max(dts),
        "cc11_count": v["cc11_count"],
        "cc64_count": v["cc64_count"],
        "uniq_cc64": len({int(val) for _, val in v.get("cc64", [])}),
        "duration": v["duration"],
    }


def make_fonts() -> dict[str, ImageFont.FreeTypeFont]:
    return {
        "h1": load_font(44, bold=True),
        "h2": load_font(24, bold=True),
        "sub": load_font(21, bold=False),
        "pill": load_font(15, bold=True),
        "body": load_font(16, bold=False),
        "mono": load_font(14, mono=True),
        "mono_sm": load_font(12, mono=True),
    }


def draw_intro(fonts: dict[str, ImageFont.FreeTypeFont]) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([64, 96, W - 64, H - 96], radius=22, fill=CARD, outline=BORDER, width=2)
    draw.text((W // 2, 238), "Schumann: Traumerei", font=fonts["h1"], fill=TEXT_FG, anchor="mm")
    draw.text(
        (W // 2, 306),
        "Kinderszenen Op. 15 No. 7 (4/4, 64 BPM): Baseline vs Synthetic vs Concert Pianists",
        font=fonts["sub"],
        fill=(186, 198, 218),
        anchor="mm",
    )
    pill_w = 268
    pill_gap = 24
    total_w = len(VARIANTS) * pill_w + (len(VARIANTS) - 1) * pill_gap
    px = (W - total_w) // 2
    for meta in VARIANTS:
        color = meta["accent"]
        draw.rounded_rectangle([px, 384, px + pill_w, 430], radius=10, fill=(28, 33, 45), outline=color, width=2)
        draw.text((px + pill_w // 2, 407), meta["pill"], font=fonts["pill"], fill=color, anchor="mm")
        px += pill_w + pill_gap
    draw.text(
        (W // 2, 504),
        "Opening A section (pickup and bars 1 to 8) on Yamaha C5 Salamander Grand Piano",
        font=fonts["body"],
        fill=TEXT_MUTED,
        anchor="mm",
    )
    draw.text(
        (W // 2, 540),
        "Timestral 5M  |  Unseen piece evaluation trained on real ASAP concert pianist MIDI",
        font=fonts["mono"],
        fill=(110, 128, 152),
        anchor="mm",
    )
    return img


def draw_transition(fonts: dict[str, ImageFont.FreeTypeFont], meta: dict[str, Any]) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    accent = meta["accent"]
    draw.rounded_rectangle([180, 220, W - 180, H - 220], radius=20, fill=CARD, outline=accent, width=3)
    draw.text((W // 2, 332), meta["label"], font=fonts["h2"], fill=TEXT_FG, anchor="mm")
    draw.text((W // 2, 388), meta["pedal_desc"], font=fonts["body"], fill=accent, anchor="mm")
    return img


def draw_outro(fonts: dict[str, ImageFont.FreeTypeFont], full_stats: dict[str, dict[str, Any]]) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([54, 48, W - 54, H - 48], radius=20, fill=CARD, outline=BORDER, width=2)
    b_s = full_stats["baseline"]
    r_s = full_stats["finetuned_romantic"]
    c_s = full_stats["finetuned_concert"]
    draw.text((W // 2, 100), f"Full Schumann Traumerei Comparison ({b_s['total_notes']} Notes)", font=fonts["h2"], fill=TEXT_FG, anchor="mm")
    draw.text(
        (W // 2, 136),
        "Kinderszenen Op. 15 No. 7, 4/4, 64 BPM, Yamaha C5 Salamander Grand Piano",
        font=fonts["body"],
        fill=TEXT_MUTED,
        anchor="mm",
    )

    headers = ["Metric (full piece)", "Without Timestral", "Synthetic FT", "Concert Pianist FT"]
    cols_x = [88, 466, 718, 972]
    y_hdr = 192
    draw.rectangle([72, y_hdr - 18, W - 72, y_hdr + 26], fill=(30, 36, 48))
    colors = [TEXT_MUTED] + [m["accent"] for m in VARIANTS]
    for cx, title, col in zip(cols_x, headers, colors):
        draw.text((cx, y_hdr + 4), title, font=fonts["pill"], fill=col, anchor="lm")
    rows = [
        ("Velocity range (unique)", f"{b_s['vel_min']} to {b_s['vel_max']} ({b_s['uniq_vel']})", f"{r_s['vel_min']} to {r_s['vel_max']} ({r_s['uniq_vel']})", f"{c_s['vel_min']} to {c_s['vel_max']} ({c_s['uniq_vel']})"),
        ("Velocity spread (std)", f"{b_s['vel_std']:.2f}", f"{r_s['vel_std']:.2f}", f"{c_s['vel_std']:.2f}"),
        ("Melody vs Accompaniment", f"{b_s['hi_lo']:+.1f}", f"{r_s['hi_lo']:+.1f}", f"{c_s['hi_lo']:+.1f}"),
        ("Onset timing shift (max abs)", f"{max(abs(b_s['dt_min']), abs(b_s['dt_max'])):.1f}ms", f"{max(abs(r_s['dt_min']), abs(r_s['dt_max'])):.1f}ms", f"{max(abs(c_s['dt_min']), abs(c_s['dt_max'])):.1f}ms"),
        ("Total duration (sec)", f"{b_s['duration']:.2f}s", f"{r_s['duration']:.2f}s", f"{c_s['duration']:.2f}s"),
        ("CC64 sustain pedal", f"{b_s['cc64_count']} binary", f"{r_s['cc64_count']} binary", f"{c_s['cc64_count']} cont. ({c_s['uniq_cc64']} lv)"),
        ("CC11 expression events", str(b_s["cc11_count"]), str(r_s["cc11_count"]), str(c_s["cc11_count"])),
    ]
    for idx, row in enumerate(rows):
        ry = 252 + idx * 52
        if idx % 2 == 1:
            draw.rectangle([72, ry - 18, W - 72, ry + 26], fill=(20, 24, 32))
        for c_i, (cx, val) in enumerate(zip(cols_x, row)):
            fnt = fonts["pill"] if c_i == 0 else fonts["mono"]
            col = TEXT_FG if c_i == 0 else (colors[c_i] if c_i == 3 else (218, 226, 238))
            draw.text((cx, ry + 4), val, font=fnt, fill=col, anchor="lm")

    draw.text(
        (W // 2, 638),
        "Identical physical piano synth and reverb (Variant 3 adds learned CC64 half pedal)",
        font=fonts["mono_sm"],
        fill=TEXT_MUTED,
        anchor="mm",
    )
    return img


def draw_variant_base(
    fonts: dict[str, ImageFont.FreeTypeFont],
    meta: dict[str, Any],
    win_notes: list[list[Any]],
    win_base: list[list[Any]],
    cc64: list[list[float]],
    stats_w: dict[str, Any],
    win_span: float,
) -> tuple[Image.Image, dict[str, float]]:
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    accent = meta["accent"]

    px = 36
    pill_w = 256
    for v_m in VARIANTS:
        active = v_m["key"] == meta["key"]
        fill = (32, 38, 52) if active else (20, 24, 32)
        outline = v_m["accent"] if active else BORDER
        tcol = v_m["accent"] if active else TEXT_MUTED
        draw.rounded_rectangle([px, 20, px + pill_w, 58], radius=9, fill=fill, outline=outline, width=2 if active else 1)
        draw.text((px + pill_w // 2, 39), v_m["pill"], font=fonts["pill"], fill=tcol, anchor="mm")
        px += pill_w + 14

    draw.text((36, 82), meta["label"], font=fonts["h2"], fill=TEXT_FG, anchor="lm")
    draw.text((W - 36, 82), meta["pedal_desc"], font=fonts["mono_sm"], fill=accent, anchor="rm")

    x0, x1 = 76, W - 36
    pw = x1 - x0
    t_max = win_span + 0.35
    pr_y0, pr_y1 = 108, 382
    vel_y0, vel_y1 = 406, 584
    ped_y0, ped_y1 = 602, 646

    def x_of(t_s: float) -> float:
        return x0 + (max(0.0, min(t_max, t_s)) / t_max) * pw

    draw.rounded_rectangle([x0, pr_y0, x1, pr_y1], radius=10, fill=CARD, outline=BORDER, width=1)
    draw.rounded_rectangle([x0, vel_y0, x1, vel_y1], radius=10, fill=CARD, outline=BORDER, width=1)
    draw.rounded_rectangle([x0, ped_y0, x1, ped_y1], radius=8, fill=CARD, outline=BORDER, width=1)

    for s_t, ch_lbl in BAR_LINES:
        bx = x_of(s_t)
        draw.line([(bx, pr_y0), (bx, pr_y1)], fill=(60, 68, 86), width=1)
        draw.line([(bx, vel_y0), (bx, vel_y1)], fill=(60, 68, 86), width=1)
        draw.line([(bx, ped_y0), (bx, ped_y1)], fill=(60, 68, 86), width=1)
        draw.text((bx + 6, pr_y0 + 16), ch_lbl, font=fonts["mono_sm"], fill=(190, 202, 220), anchor="lm")

    p_lo, p_hi = 36, 84
    for midi in (41, 48, 55, 62, 69, 77, 81):
        frac = (midi - p_lo) / float(p_hi - p_lo)
        py = pr_y1 - 14 - frac * (pr_y1 - pr_y0 - 44)
        draw.line([(x0 + 1, py), (x1 - 1, py)], fill=GRID_LINE, width=1)
        draw.text((x0 - 10, py), midi_name(midi), font=fonts["mono_sm"], fill=TEXT_MUTED, anchor="rm")

    v_lo, v_hi = 24, 90
    for gv in (30, 45, 60, 75, 85):
        frac = (gv - v_lo) / float(v_hi - v_lo)
        vy = vel_y1 - 16 - frac * (vel_y1 - vel_y0 - 32)
        draw.line([(x0 + 1, vy), (x1 - 1, vy)], fill=GRID_LINE, width=1)
        draw.text((x0 - 10, vy), str(gv), font=fonts["mono_sm"], fill=TEXT_MUTED, anchor="rm")
    draw.text((x0 + 10, vel_y0 + 14), "Note Velocity (gray = baseline)", font=fonts["mono_sm"], fill=TEXT_MUTED, anchor="lm")

    draw.text((x0 - 10, (ped_y0 + ped_y1) // 2), "CC64", font=fonts["mono_sm"], fill=TEXT_MUTED, anchor="rm")
    ped_top = ped_y0 + 6
    ped_bot = ped_y1 - 6
    full_h = ped_bot - ped_top
    is_cont = len(cc64) > 40
    cur_t = 0.0
    cur_val = 0
    for tc, val in sorted(cc64, key=lambda x: x[0]):
        if tc > t_max:
            break
        tc_c = max(0.0, float(tc))
        if cur_val >= 8 and tc_c > cur_t:
            sx0, sx1 = x_of(cur_t), x_of(tc_c)
            if sx1 > sx0 + (0.0 if is_cont else 2.0):
                bh = max(3, round(full_h * cur_val / 127.0))
                if is_cont:
                    draw.rectangle([sx0, ped_bot - bh, sx1, ped_bot], fill=(24, 112, 62))
                    draw.line([(sx0, ped_bot - bh), (sx1, ped_bot - bh)], fill=PEDAL_GREEN, width=1)
                else:
                    draw.rounded_rectangle([sx0, ped_bot - bh, sx1, ped_bot], radius=4, fill=(24, 112, 62), outline=PEDAL_GREEN, width=1)
        cur_t = max(cur_t, tc_c)
        cur_val = int(val)
    if cur_val >= 8 and win_span > cur_t:
        sx0, sx1 = x_of(cur_t), x_of(win_span)
        if sx1 > sx0 + (0.0 if is_cont else 2.0):
            bh = max(3, round(full_h * cur_val / 127.0))
            if is_cont:
                draw.rectangle([sx0, ped_bot - bh, sx1, ped_bot], fill=(24, 112, 62))
                draw.line([(sx0, ped_bot - bh), (sx1, ped_bot - bh)], fill=PEDAL_GREEN, width=1)
            else:
                draw.rounded_rectangle([sx0, ped_bot - bh, sx1, ped_bot], radius=4, fill=(24, 112, 62), outline=PEDAL_GREEN, width=1)

    for t_on, t_off, midi, vel, _, _ in win_notes:
        nx0 = x_of(t_on)
        nx1 = max(nx0 + 4, x_of(t_off))
        frac = (midi - p_lo) / float(p_hi - p_lo)
        ny = pr_y1 - 14 - frac * (pr_y1 - pr_y0 - 44)
        v_norm = max(0.25, min(1.0, (vel - 42) / 44.0))
        fill_c = tuple(int(c * (0.42 + 0.48 * v_norm)) for c in accent)
        draw.rounded_rectangle([nx0, ny - 4, nx1, ny + 4], radius=2, fill=fill_c, outline=accent, width=1)

    if meta["key"] != "baseline":
        for t_on, _, _, vel, _, _ in win_base:
            bx = x_of(t_on)
            frac = (vel - v_lo) / float(v_hi - v_lo)
            by = vel_y1 - 16 - max(0.0, min(1.0, frac)) * (vel_y1 - vel_y0 - 32)
            draw.ellipse([bx - 3, by - 3, bx + 3, by + 3], fill=(100, 116, 139))

    for t_on, _, _, vel, _, _ in win_notes:
        vx = x_of(t_on)
        frac = (vel - v_lo) / float(v_hi - v_lo)
        vy = vel_y1 - 16 - max(0.0, min(1.0, frac)) * (vel_y1 - vel_y0 - 32)
        draw.line([(vx, vel_y1 - 16), (vx, vy)], fill=tuple(int(c * 0.45) for c in accent), width=2)
        draw.ellipse([vx - 3.5, vy - 3.5, vx + 3.5, vy + 3.5], fill=accent)

    footer = (
        f"Bars 1 to 8:  Vel {stats_w['vel_min']} to {stats_w['vel_max']} ({stats_w['uniq_vel']} unique)   |   "
        f"Melody vs Acc {stats_w['hi_lo']:+.1f}   |   "
        f"Onset shift {stats_w['dt_min']:+.1f} to {stats_w['dt_max']:+.1f}ms"
    )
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


def main() -> None:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    trm = data["traumerei"]["variants"]
    base_full = trm["baseline"]["notes"]

    sample_cache: dict[str, np.ndarray] = {}
    sliced = []
    max_span = WIN_MUSIC_SEC
    for meta in VARIANTS:
        v = trm[meta["key"]]
        wn, wb, cc64, w_span = slice_window_notes(v, base_full)
        max_span = max(max_span, w_span)
        sliced.append((meta, wn, wb, cc64, v, w_span))

    clip_sec = max(CLIP_SEC, max_span + 0.55)
    clips: list[np.ndarray] = []
    for _, wn, _, cc64, _, _ in sliced:
        raw = render_piano_audio(
            wn,
            cc64,
            SALAMANDER_DIR,
            clip_sec,
            sr=SR,
            reverb_wet=0.16,
            reverb_dry=0.96,
            tail_fade_s=0.65,
            sample_cache=sample_cache,
        )
        clips.append(apply_master_limiter(match_active_rms(raw, target_rms=0.095), max_peak=0.88))
    print(f"Decoded {len(sample_cache)} unique Salamander stereo MP3 samples (clip_sec={clip_sec:.2f}s)")

    intro = np.zeros((int(round(INTRO_SEC * SR)), 2), dtype=np.float32)
    gap = np.zeros((int(round(GAP_SEC * SR)), 2), dtype=np.float32)
    outro = np.zeros((int(round(OUTRO_SEC * SR)), 2), dtype=np.float32)
    segs: list[np.ndarray] = [intro]
    for i, c in enumerate(clips):
        if i > 0:
            segs.append(gap)
        segs.append(c)
    segs.append(outro)
    full = np.concatenate(segs, axis=0)

    pcm16 = np.clip(full * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(WAV_PATH), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm16.tobytes())

    for meta, clip in zip(VARIANTS, clips):
        _save_mp3_from_f32(clip, meta["mp3_path"])
    print(f"Wrote temp WAV ({full.shape[0] / SR:.2f}s) and {len(clips)} standalone MP3s")

    fonts = make_fonts()
    full_stats = {m["key"]: compute_stats(trm[m["key"]]["notes"], base_full, trm[m["key"]]) for m in VARIANTS}
    intro_img = draw_intro(fonts)
    outro_img = draw_outro(fonts, full_stats)

    bases = []
    for meta, wn, wb, cc64, v, _ in sliced:
        sw = compute_stats(wn, wb, v)
        b_img, geom = draw_variant_base(fonts, meta, wn, wb, cc64, sw, max_span)
        bases.append((meta, wn, b_img, geom, draw_transition(fonts, meta)))

    ffmpeg_cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:0",
        "-i", str(WAV_PATH),
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(MP4_PATH),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    def write_frame(img: Image.Image) -> None:
        proc.stdin.write(img.tobytes())

    for _ in range(int(round(INTRO_SEC * FPS))):
        write_frame(intro_img)
    clip_frames = int(round(clip_sec * FPS))
    gap_frames = int(round(GAP_SEC * FPS))
    for v_idx, (meta, wn, base_img, geom, trans_img) in enumerate(bases):
        if v_idx > 0:
            for _ in range(gap_frames):
                write_frame(trans_img)
        accent = meta["accent"]
        x0, pw, t_max = geom["x0"], geom["pw"], geom["t_max"]
        pr_y0, pr_y1, ped_y1 = geom["pr_y0"], geom["pr_y1"], geom["ped_y1"]
        p_lo, p_hi = geom["p_lo"], geom["p_hi"]
        for f_i in range(clip_frames):
            t_now = f_i / float(FPS)
            frame = base_img.copy()
            d = ImageDraw.Draw(frame)
            for t_on, t_off, midi, _, _, _ in wn:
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
    for _ in range(int(round(OUTRO_SEC * FPS))):
        write_frame(outro_img)

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed: {rc}")
    print(f"Wrote MP4 {MP4_PATH} ({MP4_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

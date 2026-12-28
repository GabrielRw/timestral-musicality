"""Render a 3 variant 1280x720 30fps Satie Gymnopedie No. 1 piano comparison video with Salamander audio."""

from __future__ import annotations

import json
import math
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from piano_synth import apply_master_limiter, match_active_rms, render_piano_audio

import os
REPO_DIR = Path(__file__).resolve().parents[1]
DEMO_DIR = REPO_DIR / "demo"
ARTIFACT_DIR = DEMO_DIR / "video"
SALAMANDER_DIR = Path(os.environ.get("SALAMANDER_DIR", str(REPO_DIR / "local_audio" / "salamander")))
DATA_PATH = REPO_DIR / "results" / "trumpet_demo_data.json"
WAV_PATH = Path("/tmp/satie_comparison_audio.wav")
AUDIO_DIR = DEMO_DIR / "audio"
MP3_BASE_PATH = AUDIO_DIR / "satie_without_timestral.mp3"
MP3_ROM_PATH = AUDIO_DIR / "satie_finetuned_romantic.mp3"
MP3_CON_PATH = AUDIO_DIR / "satie_finetuned_concert.mp3"
MP4_PATH = ARTIFACT_DIR / "satie_gymnopedie1_comparison.mp4"

W, H = 1280, 720
FPS = 30
SR = 48000

# Opening 16 bars at 74 BPM, 3/4 meter: 1 bar = 2.432432s
BAR_SEC = 3.0 * 60.0 / 74.0
WIN_START_BAR = 3
WIN_END_BAR = 9  # inclusive -> 7 bars (bars 3..9)
WIN_START_SEC = (WIN_START_BAR - 1) * BAR_SEC
WIN_MUSIC_SEC = (WIN_END_BAR - WIN_START_BAR + 1) * BAR_SEC  # 17.027s

INTRO_SEC = 1.8
CLIP_SEC = 18.2
GAP_SEC = 0.7
OUTRO_SEC = 3.6

BG = (15, 18, 24)
CARD = (23, 27, 36)
BORDER = (46, 53, 68)
TEXT_FG = (238, 242, 248)
TEXT_MUTED = (148, 163, 184)
GRID_LINE = (35, 41, 54)
PEDAL_GREEN = (34, 197, 94)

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

CHORDS = [
    (0 * BAR_SEC, "Bar 3: Gmaj7"),
    (1 * BAR_SEC, "Bar 4: Dmaj7"),
    (2 * BAR_SEC, "Bar 5: Gmaj7"),
    (3 * BAR_SEC, "Bar 6: Dmaj7"),
    (4 * BAR_SEC, "Bar 7: Gmaj7"),
    (5 * BAR_SEC, "Bar 8: Dmaj7"),
    (6 * BAR_SEC, "Bar 9: Gmaj7"),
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


def slice_window_notes(variant: dict[str, Any], base_notes: list[list[Any]]) -> tuple[list[list[Any]], list[list[Any]], list[list[float]], float]:
    win_end_base = WIN_START_SEC + WIN_MUSIC_SEC
    idxs = [i for i, bn in enumerate(base_notes) if WIN_START_SEC - 0.04 <= bn[0] < win_end_base - 0.04]
    if not idxs:
        return [], [], [], WIN_MUSIC_SEC
    next_idx = idxs[-1] + 1
    win_t0 = float(variant["notes"][idxs[0]][0])
    base_t0 = float(base_notes[idxs[0]][0])
    # Measure bar 3..9 span up to the first note of bar 10 (avoiding tied melody notes lasting into bar 12)
    if next_idx < len(variant["notes"]):
        win_span = max(WIN_MUSIC_SEC - 1.5, float(variant["notes"][next_idx][0]) - win_t0)
    else:
        win_span = WIN_MUSIC_SEC
    paired_notes: list[list[Any]] = []
    paired_base: list[list[Any]] = []
    for i in idxs:
        n = variant["notes"][i]
        bn = base_notes[i]
        paired_notes.append([n[0] - win_t0, min(n[1], win_t0 + win_span + 0.6) - win_t0, n[2], n[3], n[4], n[5]])
        paired_base.append([bn[0] - base_t0, min(bn[1], base_t0 + win_span + 0.6) - base_t0, bn[2], bn[3], bn[4], bn[5]])
    cc64_shifted: list[list[float]] = []
    prev_val = 0
    for tc, val in sorted(variant.get("cc64", []), key=lambda x: x[0]):
        if tc < win_t0 - 0.01:
            prev_val = int(val)
        elif tc <= win_t0 + win_span + 0.6:
            cc64_shifted.append([tc - win_t0, int(val)])
    if prev_val >= 8 and (not cc64_shifted or cc64_shifted[0][0] > 0.001):
        cc64_shifted.insert(0, [0.0, prev_val])
    return paired_notes, paired_base, cc64_shifted, win_span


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
    mel_v = [int(n[3]) for n in notes if int(n[2]) >= 66]
    acc_v = [int(n[3]) for n in notes if int(n[2]) < 66]
    diff = (sum(mel_v) / len(mel_v) - sum(acc_v) / len(acc_v)) if (mel_v and acc_v) else 0.0
    m_vel = sum(vels) / len(vels)
    std_vel = math.sqrt(sum((x - m_vel) ** 2 for x in vels) / len(vels))
    return {
        "vel_min": min(vels),
        "vel_max": max(vels),
        "vel_std": std_vel,
        "uniq_vel": len(set(vels)),
        "hi_lo": diff,
        "dt_min": min(dts),
        "dt_max": max(dts),
        "bpm_min": v["bpm_min"],
        "bpm_max": v["bpm_max"],
        "cc11_count": v["cc11_count"],
        "cc64_count": v.get("cc64_count", len(v.get("cc64", []))),
        "uniq_cc64": len({int(ev[1]) for ev in v.get("cc64", [])}),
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
    draw.text((W // 2, 238), "Satie: Gymnopedie No. 1", font=fonts["h1"], fill=TEXT_FG, anchor="mm")
    draw.text(
        (W // 2, 306),
        "Piano Comparison (3/4, 74 BPM): Baseline vs Synthetic vs Concert Pianists",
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
        "Bars 3 to 9 rendered with Yamaha C5 Salamander Grand Piano (5 velocity layers, physical CC64 pedal)",
        font=fonts["body"],
        fill=TEXT_MUTED,
        anchor="mm",
    )
    draw.text(
        (W // 2, 540),
        "Timestral 5M  |  Polyphonic top voice tracking on slow cantabile waltz texture",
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
    draw.text((W // 2, 100), "Full 16 Bar Satie Gymnopedie No. 1 Comparison", font=fonts["h2"], fill=TEXT_FG, anchor="mm")
    draw.text(
        (W // 2, 136),
        "Slow 3/4 cantabile waltz, 74 BPM, Yamaha C5 Salamander Grand Piano",
        font=fonts["body"],
        fill=TEXT_MUTED,
        anchor="mm",
    )

    headers = ["Metric (16 bars)", "Without Timestral", "Synthetic FT", "Concert Pianist FT"]
    cols_x = [88, 466, 718, 972]
    y_hdr = 192
    draw.rectangle([72, y_hdr - 18, W - 72, y_hdr + 26], fill=(30, 36, 48))
    colors = [TEXT_MUTED] + [m["accent"] for m in VARIANTS]
    for cx, title, col in zip(cols_x, headers, colors):
        draw.text((cx, y_hdr + 4), title, font=fonts["pill"], fill=col, anchor="lm")

    b_s = full_stats["baseline"]
    r_s = full_stats["finetuned_romantic"]
    c_s = full_stats["finetuned_concert"]
    rows = [
        ("Velocity range (unique)", f"{b_s['vel_min']} to {b_s['vel_max']} ({b_s['uniq_vel']})", f"{r_s['vel_min']} to {r_s['vel_max']} ({r_s['uniq_vel']})", f"{c_s['vel_min']} to {c_s['vel_max']} ({c_s['uniq_vel']})"),
        ("Velocity spread (std)", f"{b_s['vel_std']:.2f}", f"{r_s['vel_std']:.2f}", f"{c_s['vel_std']:.2f}"),
        ("Melody vs Accompaniment", f"{b_s['hi_lo']:+.1f}", f"{r_s['hi_lo']:+.1f}", f"{c_s['hi_lo']:+.1f}"),
        ("Tempo breathing (BPM)", f"{b_s['bpm_min']:.1f} to {b_s['bpm_max']:.1f}", f"{r_s['bpm_min']:.1f} to {r_s['bpm_max']:.1f}", f"{c_s['bpm_min']:.1f} to {c_s['bpm_max']:.1f}"),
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
        "Physical Salamander piano synth with half pedaling, hammer warmth, sympathetic resonance, and hall reverb",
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
    t_max = win_span + 0.6
    pr_y0, pr_y1 = 108, 382
    vel_y0, vel_y1 = 406, 584
    ped_y0, ped_y1 = 602, 646

    def x_of(t_s: float) -> float:
        return x0 + (max(0.0, min(t_max, t_s)) / t_max) * pw

    draw.rounded_rectangle([x0, pr_y0, x1, pr_y1], radius=10, fill=CARD, outline=BORDER, width=1)
    draw.rounded_rectangle([x0, vel_y0, x1, vel_y1], radius=10, fill=CARD, outline=BORDER, width=1)
    draw.rounded_rectangle([x0, ped_y0, x1, ped_y1], radius=8, fill=CARD, outline=BORDER, width=1)

    for s_t, ch_lbl in CHORDS:
        bx = x_of(s_t)
        draw.line([(bx, pr_y0), (bx, pr_y1)], fill=(60, 68, 86), width=1)
        draw.line([(bx, vel_y0), (bx, vel_y1)], fill=(60, 68, 86), width=1)
        draw.line([(bx, ped_y0), (bx, ped_y1)], fill=(60, 68, 86), width=1)
        draw.text((bx + 8, pr_y0 + 16), ch_lbl, font=fonts["mono_sm"], fill=(190, 202, 220), anchor="lm")
    draw.line([(x_of(WIN_MUSIC_SEC), pr_y0), (x_of(WIN_MUSIC_SEC), pr_y1)], fill=(60, 68, 86), width=1)

    # Pitch range covers D2 (38) through A5 (81)
    p_lo, p_hi = 36, 84
    for midi in (38, 43, 55, 62, 69, 76, 81):
        frac = (midi - p_lo) / float(p_hi - p_lo)
        py = pr_y1 - 14 - frac * (pr_y1 - pr_y0 - 44)
        draw.line([(x0 + 1, py), (x1 - 1, py)], fill=GRID_LINE, width=1)
        draw.text((x0 - 10, py), midi_name(midi), font=fonts["mono_sm"], fill=TEXT_MUTED, anchor="rm")

    v_lo, v_hi = 18, 94
    for gv in (25, 40, 55, 70, 85):
        frac = (gv - v_lo) / float(v_hi - v_lo)
        vy = vel_y1 - 16 - frac * (vel_y1 - vel_y0 - 32)
        draw.line([(x0 + 1, vy), (x1 - 1, vy)], fill=GRID_LINE, width=1)
        draw.text((x0 - 10, vy), str(gv), font=fonts["mono_sm"], fill=TEXT_MUTED, anchor="rm")
    draw.text((x0 + 10, vel_y0 + 14), "Note Velocity (gray = baseline)", font=fonts["mono_sm"], fill=TEXT_MUTED, anchor="lm")

    draw.text((x0 - 10, (ped_y0 + ped_y1) // 2), "CC64", font=fonts["mono_sm"], fill=TEXT_MUTED, anchor="rm")
    cc_sorted = sorted(cc64, key=lambda x: x[0])
    bot_y = ped_y1 - 6
    full_h = bot_y - (ped_y0 + 6)
    use_rect = len(cc_sorted) > 40
    cur_val = 0
    seg_start = 0.0
    for tc, val in cc_sorted:
        if tc > t_max:
            break
        tc_c = max(0.0, tc)
        if cur_val >= 8 and tc_c > seg_start:
            sx0, sx1 = x_of(seg_start), x_of(tc_c)
            if sx1 > sx0 + 0.5:
                seg_h = max(3, round(full_h * cur_val / 127.0))
                sy0 = bot_y - seg_h
                if use_rect:
                    draw.rectangle([sx0, sy0, sx1, bot_y], fill=(24, 112, 62), outline=PEDAL_GREEN, width=1)
                elif sx1 > sx0 + 2:
                    draw.rounded_rectangle([sx0, sy0, sx1, bot_y], radius=4, fill=(24, 112, 62), outline=PEDAL_GREEN, width=1)
        seg_start = tc_c
        cur_val = int(val)
    if cur_val >= 8 and seg_start < t_max:
        sx0, sx1 = x_of(seg_start), x_of(t_max if use_rect else min(t_max, WIN_MUSIC_SEC + 0.3))
        if sx1 > sx0 + 0.5:
            seg_h = max(3, round(full_h * cur_val / 127.0))
            sy0 = bot_y - seg_h
            if use_rect:
                draw.rectangle([sx0, sy0, sx1, bot_y], fill=(24, 112, 62), outline=PEDAL_GREEN, width=1)
            elif sx1 > sx0 + 2:
                draw.rounded_rectangle([sx0, sy0, sx1, bot_y], radius=4, fill=(24, 112, 62), outline=PEDAL_GREEN, width=1)

    for t_on, t_off, midi, vel, _, _ in win_notes:
        nx0 = x_of(t_on)
        nx1 = max(nx0 + 5, x_of(t_off))
        frac = (midi - p_lo) / float(p_hi - p_lo)
        ny = pr_y1 - 14 - frac * (pr_y1 - pr_y0 - 44)
        v_norm = max(0.25, min(1.0, (vel - 28) / 42.0))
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
        draw.ellipse([vx - 4, vy - 4, vx + 4, vy + 4], fill=accent)

    footer = (
        f"Bars 3 to 9:  Vel {stats_w['vel_min']} to {stats_w['vel_max']} ({stats_w['uniq_vel']} unique)   |   "
        f"Melody vs Acc {stats_w['hi_lo']:+.1f}   |   "
        f"Tempo {stats_w['bpm_min']:.1f} to {stats_w['bpm_max']:.1f} BPM"
    )
    draw.text((36, 682), footer, font=fonts["mono"], fill=(203, 213, 225), anchor="lm")

    geom = {"x0": float(x0), "pw": float(pw), "t_max": float(t_max), "pr_y0": float(pr_y0), "pr_y1": float(pr_y1), "ped_y1": float(ped_y1), "p_lo": float(p_lo), "p_hi": float(p_hi)}
    return img, geom


def main() -> None:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    satie = data["satie_gym1"]["variants"]
    base_full = satie["baseline"]["notes"]

    sample_cache: dict[str, np.ndarray] = {}
    sliced = []
    max_win_end = WIN_MUSIC_SEC
    for meta in VARIANTS:
        v = satie[meta["key"]]
        wn, wb, cc64, w_span = slice_window_notes(v, base_full)
        max_win_end = max(max_win_end, w_span)
        sliced.append((meta, wn, wb, cc64, v, w_span))

    clip_sec = max(18.8, max_win_end + 1.1)
    clips = [
        apply_master_limiter(
            match_active_rms(
                render_piano_audio(
                    wn,
                    cc64,
                    SALAMANDER_DIR,
                    clip_sec,
                    sr=SR,
                    reverb_wet=0.16,
                    reverb_dry=0.96,
                    tail_fade_s=0.65,
                    sample_cache=sample_cache,
                ),
                target_rms=0.095,
            ),
            max_peak=0.88,
        )
        for _, wn, _, cc64, _, _ in sliced
    ]
    print(f"Decoded {len(sample_cache)} unique Salamander stereo MP3 samples (clip_sec={clip_sec:.2f}s)")

    intro = np.zeros((int(round(INTRO_SEC * SR)), 2), dtype=np.float32)
    gap = np.zeros((int(round(GAP_SEC * SR)), 2), dtype=np.float32)
    outro = np.zeros((int(round(OUTRO_SEC * SR)), 2), dtype=np.float32)
    segments: list[np.ndarray] = [intro]
    for i, clip in enumerate(clips):
        if i > 0:
            segments.append(gap)
        segments.append(clip)
    segments.append(outro)
    full = np.concatenate(segments, axis=0)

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
    full_stats = {m["key"]: compute_stats(satie[m["key"]]["notes"], base_full, satie[m["key"]]) for m in VARIANTS}
    intro_img = draw_intro(fonts)
    outro_img = draw_outro(fonts, full_stats)

    bases = []
    for meta, wn, wb, cc64, v, w_span in sliced:
        sw = compute_stats(wn, wb, v)
        b_img, geom = draw_variant_base(fonts, meta, wn, wb, cc64, sw, max_win_end)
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
                    nx1 = max(nx0 + 6, x0 + (max(0.0, min(t_max, t_off)) / t_max) * pw)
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

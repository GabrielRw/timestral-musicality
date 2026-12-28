"""Render the Mistral styled Same Pedal Keystroke Touch Proof video for Timestral 5M V4.

Every paired comparison uses 100 percent identical deterministic CC64 sustain pedal events
and 0.00 ms unintended chord spread so 100 percent of what you hear is learned keystroke touch:
  Part 1: Bach Prelude in C (BWV 846): Baroque Touch vs Romantic Touch
  Part 2: Schumann Traumerei (Op. 15 No. 7): Single Pianist Yarden vs Huang
  Part 3: Satie Gymnopedie No. 1: Baroque Touch vs Impressionist Touch
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from piano_synth import apply_master_limiter, match_active_rms, render_piano_audio  # noqa: E402

REPO_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = REPO_DIR / "results" / "touch_v4_demo_data.json"
LOGO_PATH = REPO_DIR / "docs" / "assets" / "logo.png"
VIDEO_DIR = REPO_DIR / "demo" / "video"
MP4_PATH = VIDEO_DIR / "mistral_same_pedal_touch_showcase.mp4"
WAV_PATH = Path("/tmp/mistral_same_pedal_touch_audio.wav")
SALAMANDER_DIR = Path(
    os.environ.get(
        "SALAMANDER_DIR",
        "/Volumes/Crucial X9/Development/Documents/ChatGPT/Guillaume/public/audio/salamander",
    )
)

GITHUB_TIMESTRAL = "github.com/GabrielRw/timestral-musicality"
GITHUB_SHEET2MIDI = "github.com/GabrielRw/sheet2midi"

W, H = 1280, 720
FPS = 30
SR = 48000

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
TEXT_FG = (252, 245, 234)
TEXT_MUTED = (182, 164, 144)

GOLD = (255, 216, 0)
AMBER = (255, 175, 0)
ORANGE = (255, 130, 5)
CORAL = (250, 80, 15)
RED = (225, 55, 25)
COOL = (145, 180, 215)
TEAL = (90, 200, 185)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for c in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ):
        if Path(c).is_file():
            try:
                return ImageFont.truetype(c, size)
            except Exception:
                continue
    return ImageFont.load_default()


F_TITLE = _load_font(38, bold=True)
F_H1 = _load_font(26, bold=True)
F_H2 = _load_font(20, bold=True)
F_BODY = _load_font(17, bold=False)
F_SMALL = _load_font(14, bold=False)
F_SMALL_B = _load_font(14, bold=True)
F_TINY_B = _load_font(11, bold=True)
F_MONO = _load_font(15, bold=True)


def _ribbon(draw: ImageDraw.ImageDraw, y0: int = 0, band_h: int = 3) -> None:
    for i, col in enumerate(MISTRAL_BANDS):
        draw.rectangle([0, y0 + i * band_h, W, y0 + (i + 1) * band_h], fill=col)


def _footer(draw: ImageDraw.ImageDraw, right_text: str = "") -> None:
    draw.line([(40, H - 40), (W - 40, H - 40)], fill=BORDER, width=1)
    draw.text((40, H - 30), f"{GITHUB_TIMESTRAL}   |   {GITHUB_SHEET2MIDI}", font=F_SMALL, fill=TEXT_MUTED)
    if right_text:
        bb = draw.textbbox((0, 0), right_text, font=F_SMALL)
        draw.text((W - 40 - (bb[2] - bb[0]), H - 30), right_text, font=F_SMALL, fill=TEXT_MUTED)


def _load_logo(max_h: int) -> Image.Image | None:
    if not LOGO_PATH.is_file():
        return None
    img = Image.open(LOGO_PATH).convert("RGBA")
    return img.resize((max(1, int(img.width * (max_h / max(1, img.height)))), max_h), Image.Resampling.LANCZOS)


def _intro_frame(logo: Image.Image | None) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    _ribbon(draw, 0, 4)
    if logo is not None:
        im.paste(logo, ((W - logo.width) // 2, 86), logo)
    title = "Timestral 5M V4: Same Pedal Keystroke Proof"
    bb = draw.textbbox((0, 0), title, font=F_TITLE)
    draw.text(((W - (bb[2] - bb[0])) // 2, 326), title, font=F_TITLE, fill=TEXT_FG)
    sub = "100% identical CC64 sustain pedal: hear only how the keys are pressed"
    bb2 = draw.textbbox((0, 0), sub, font=F_H2)
    draw.text(((W - (bb2[2] - bb2[0])) // 2, 388), sub, font=F_H2, fill=AMBER)
    chips = [
        ("Part 1", "Bach BWV 846: Baroque vs Romantic Touch (38 identical CC64 events)", COOL),
        ("Part 2", "Schumann Traumerei: Yarden vs Huang (102 identical CC64 events)", ORANGE),
        ("Part 3", "Satie Gymnopedie No. 1: Baroque vs Impressionist Touch (32 identical CC64)", GOLD),
    ]
    y = 456
    for lbl, txt, col in chips:
        draw.rounded_rectangle([180, y, W - 180, y + 48], radius=10, fill=CARD, outline=BORDER, width=1)
        draw.rounded_rectangle([194, y + 10, 276, y + 38], radius=6, fill=col)
        draw.text((208, y + 14), lbl, font=F_SMALL_B, fill=BG)
        draw.text((294, y + 13), txt, font=F_BODY, fill=TEXT_FG)
        y += 60
    _footer(draw, "16th note grid, piece centered velocity, 0.00 ms chord spread")
    return im


def _trans_frame(tag: str, title: str, subtitle: str, accent: tuple[int, int, int]) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    _ribbon(draw, 0, 4)
    draw.rounded_rectangle([W // 2 - 110, 214, W // 2 + 110, 250], radius=18, fill=accent)
    bb_p = draw.textbbox((0, 0), tag, font=F_SMALL_B)
    draw.text(((W - (bb_p[2] - bb_p[0])) // 2, 223), tag, font=F_SMALL_B, fill=BG)
    bb_t = draw.textbbox((0, 0), title, font=F_TITLE)
    draw.text(((W - (bb_t[2] - bb_t[0])) // 2, 286), title, font=F_TITLE, fill=TEXT_FG)
    bb_s = draw.textbbox((0, 0), subtitle, font=F_H2)
    draw.text(((W - (bb_s[2] - bb_s[0])) // 2, 352), subtitle, font=F_H2, fill=TEXT_MUTED)
    _footer(draw, "IDENTICAL CC64 PEDAL LOCKED")
    return im


def _outro_frame(logo: Image.Image | None) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    _ribbon(draw, 0, 4)
    if logo is not None:
        sm = logo.resize((max(1, int(logo.width * 0.6)), max(1, int(logo.height * 0.6))), Image.Resampling.LANCZOS)
        im.paste(sm, ((W - sm.width) // 2, 52), sm)
    head = "Pure Keystroke Differences Under Identical Pedal"
    bb = draw.textbbox((0, 0), head, font=F_TITLE)
    draw.text(((W - (bb[2] - bb[0])) // 2, 212), head, font=F_TITLE, fill=TEXT_FG)
    cards = [
        ("Bach BWV 846 (Baroque vs Romantic)", "p90 IOI shift 7.4 ms vs 27.9 ms (3.8x)  |  vel diff 3.12 (max 10)", COOL),
        ("Satie Gymnopedie No. 1 (Baroque vs Imp.)", "Voicing gap +3.18 vs blended -0.76  |  p90 IOI 29.0 vs 83.4 ms", GOLD),
        ("Schumann Traumerei (Baroque vs Yarden)", "p90 IOI 23.9 vs 73.3 ms (3.1x)  |  vel diff 3.22 (max 11)  |  0.00 ms spread", ORANGE),
        ("Yarden vs Huang (Single Pianists)", "85.9 ms finger legato contrast  |  vel diff 2.39 (14x V3)  |  0 inversions", AMBER),
    ]
    y = 286
    for t, l, col in cards:
        draw.rounded_rectangle([130, y, W - 130, y + 66], radius=12, fill=CARD, outline=BORDER, width=1)
        draw.rectangle([130, y, 138, y + 66], fill=col)
        draw.text((160, y + 10), t, font=F_H2, fill=TEXT_FG)
        draw.text((160, y + 36), l, font=F_BODY, fill=TEXT_MUTED)
        y += 80
    _footer(draw, "Mistral Timestral 5M V4 Touch")
    return im


def _make_clip_bg(seg: dict[str, Any], entry: dict[str, Any], logo_sm: Image.Image | None) -> tuple[Image.Image, dict[str, Any]]:
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    _ribbon(draw, 0, 3)
    accent = seg["accent"]
    if logo_sm is not None:
        im.paste(logo_sm, (40, 24), logo_sm)
    tx = 112 if logo_sm is not None else 40
    draw.text((tx, 24), seg["piece_title"], font=F_H1, fill=TEXT_FG)
    draw.text((tx, 56), seg["desc"], font=F_SMALL, fill=TEXT_MUTED)

    # Identical Pedal lock pill + Specialist badge
    badge = seg["badge"]
    bb = draw.textbbox((0, 0), badge, font=F_H2)
    bw = bb[2] - bb[0] + 34
    draw.rounded_rectangle([W - 40 - bw, 26, W - 40, 66], radius=20, fill=accent)
    draw.text((W - 40 - bw + 17, 35), badge, font=F_H2, fill=BG)

    cc_cnt = len(entry["cc64"])
    lock_txt = f"IDENTICAL CC64 ({cc_cnt} ev)"
    bb_l = draw.textbbox((0, 0), lock_txt, font=F_TINY_B)
    lw = bb_l[2] - bb_l[0] + 22
    draw.rounded_rectangle([W - 54 - bw - lw, 34, W - 54 - bw, 58], radius=12, fill=CARD, outline=TEAL, width=1)
    draw.text((W - 54 - bw - lw + 11, 40), lock_txt, font=F_TINY_B, fill=TEAL)

    clip_sec = float(seg["clip_sec"])
    notes = [n for n in entry["notes"] if n[0] <= clip_sec]
    vels = [n[3] for n in notes]
    durs_ms = [(n[1] - n[0]) * 1000.0 for n in notes]

    stat_y = 92
    stats = [
        ("CHECKPOINT", seg["ckpt_label"], TEXT_FG),
        ("VEL MEAN / STD", f"{np.mean(vels):.1f} / {np.std(vels):.1f}", accent),
        ("VOICING GAP", seg["voicing_txt"], accent),
        ("MEAN KEY HOLD", f"{np.mean(durs_ms):.0f} ms", TEXT_FG),
        ("CHORD SPREAD", "0.00 ms", GOLD),
    ]
    cw = (W - 80 - 16 * (len(stats) - 1)) // len(stats)
    for i, (k, v, col) in enumerate(stats):
        x0 = 40 + i * (cw + 16)
        draw.rounded_rectangle([x0, stat_y, x0 + cw, stat_y + 52], radius=8, fill=CARD, outline=BORDER, width=1)
        draw.text((x0 + 12, stat_y + 8), k, font=F_TINY_B, fill=TEXT_MUTED)
        draw.text((x0 + 12, stat_y + 26), v, font=F_MONO, fill=col)

    # Piano roll
    rx0, ry0, rx1, ry1 = 40, 162, W - 40, 466
    draw.rounded_rectangle([rx0, ry0, rx1, ry1], radius=10, fill=CARD_ALT, outline=BORDER, width=1)
    pitches = [n[2] for n in notes]
    p_lo = (min(pitches) - 3) if pitches else 48
    p_hi = (max(pitches) + 3) if pitches else 84
    p_span = max(12, p_hi - p_lo)
    for g in range(1, 8):
        gx = rx0 + int((rx1 - rx0) * g / 8)
        draw.line([(gx, ry0 + 1), (gx, ry1 - 1)], fill=GRID_LINE, width=1)

    note_h = max(4, min(14, int((ry1 - ry0 - 24) / p_span)))
    for n in notes:
        t0, t1, pitch, vel = float(n[0]), min(clip_sec, float(n[1])), int(n[2]), int(n[3])
        x0 = rx0 + 6 + int((t0 / clip_sec) * (rx1 - rx0 - 12))
        x1 = max(x0 + 3, rx0 + 6 + int((t1 / clip_sec) * (rx1 - rx0 - 12)))
        cy = ry1 - 12 - int(((pitch - p_lo) / p_span) * (ry1 - ry0 - 24))
        bright = 0.28 + 0.72 * max(0.0, min(1.0, (vel - 24) / 72.0))
        col = tuple(int(c * bright * 0.72 + 24 * (1 - bright)) for c in accent)
        draw.rounded_rectangle([x0, cy - note_h // 2, x1, cy + note_h // 2], radius=3, fill=col)

    # Keystroke Velocity Stem Chart + Live Agogic Delay Curve
    vy0, vy1 = 482, 578
    draw.rounded_rectangle([rx0, vy0, rx1, vy1], radius=10, fill=CARD_ALT, outline=BORDER, width=1)
    draw.text((rx0 + 14, vy0 + 6), "KEYSTROKE VELOCITY PER NOTE (STRIKE ENERGY)", font=F_TINY_B, fill=TEXT_MUTED)
    for n in notes:
        t0, vel = float(n[0]), int(n[3])
        px = rx0 + 10 + int((t0 / clip_sec) * (rx1 - rx0 - 20))
        frac = max(0.05, min(1.0, (vel - 20) / 80.0))
        py = vy1 - 10 - int(frac * (vy1 - vy0 - 30))
        dim_c = tuple(int(c * 0.45 + 20 * 0.55) for c in accent)
        draw.line([(px, vy1 - 10), (px, py)], fill=dim_c, width=3)

    dy0, dy1 = 590, 668
    draw.rounded_rectangle([rx0, dy0, rx1, dy1], radius=10, fill=CARD_ALT, outline=BORDER, width=1)
    draw.text((rx0 + 14, dy0 + 6), "MUSICAL AGOGIC NOTE DELAY (+ms SHIFT VS STRAIGHT GRID)", font=F_TINY_B, fill=TEXT_MUTED)
    mid_dy = dy1 - 12
    pts_d = []
    for n in notes:
        t0 = float(n[0])
        dms = float(n[4]) if len(n) > 4 else 0.0
        px = rx0 + 10 + int((t0 / clip_sec) * (rx1 - rx0 - 20))
        val = max(0.0, min(1.0, abs(dms) / 360.0))
        py = mid_dy - int(val * (dy1 - dy0 - 30))
        if not pts_d or px > pts_d[-1][0]:
            pts_d.append((px, py))
    if len(pts_d) >= 2:
        poly = [(pts_d[0][0], mid_dy)] + pts_d + [(pts_d[-1][0], mid_dy)]
        dim_d = tuple(int(c * 0.25 + 20 * 0.75) for c in TEAL)
        draw.polygon(poly, fill=dim_d)
        draw.line(pts_d, fill=tuple(int(c * 0.65) for c in TEAL), width=2)

    _footer(draw, seg["right_footer"])
    geo = {
        "rx0": rx0, "ry0": ry0, "rx1": rx1, "ry1": ry1,
        "vy0": vy0, "vy1": vy1, "dy0": dy0, "dy1": dy1,
        "p_lo": p_lo, "p_span": p_span,
        "note_h": note_h, "notes": notes, "clip_sec": clip_sec, "accent": accent,
    }
    return im, geo


def _draw_overlay(base: Image.Image, geo: dict[str, Any], t: float) -> Image.Image:
    im = base.copy()
    draw = ImageDraw.Draw(im)
    rx0, ry0, rx1, ry1 = geo["rx0"], geo["ry0"], geo["rx1"], geo["ry1"]
    vy0, vy1 = geo["vy0"], geo["vy1"]
    dy0, dy1 = geo["dy0"], geo["dy1"]
    clip_sec, accent = geo["clip_sec"], geo["accent"]
    p_lo, p_span, note_h = geo["p_lo"], geo["p_span"], geo["note_h"]

    max_active_vel = 0
    cur_delay_ms = 0.0
    mid_dy = dy1 - 12
    d_pts = []
    for n in geo["notes"]:
        t0, t1, pitch, vel = float(n[0]), float(n[1]), int(n[2]), int(n[3])
        dms = float(n[4]) if len(n) > 4 else 0.0
        if t0 <= t:
            px = rx0 + 10 + int((t0 / clip_sec) * (rx1 - rx0 - 20))
            frac = max(0.05, min(1.0, (vel - 20) / 80.0))
            py = vy1 - 10 - int(frac * (vy1 - vy0 - 30))
            draw.line([(px, vy1 - 10), (px, py)], fill=accent, width=3)
            val = max(0.0, min(1.0, abs(dms) / 360.0))
            py_d = mid_dy - int(val * (dy1 - dy0 - 30))
            if not d_pts or px > d_pts[-1][0]:
                d_pts.append((px, py_d))
            cur_delay_ms = dms
        if t0 <= t <= t1:
            max_active_vel = max(max_active_vel, vel)
            x0 = rx0 + 6 + int((t0 / clip_sec) * (rx1 - rx0 - 12))
            x1 = max(x0 + 4, rx0 + 6 + int((min(clip_sec, t1) / clip_sec) * (rx1 - rx0 - 12)))
            cy = ry1 - 12 - int(((pitch - p_lo) / p_span) * (ry1 - ry0 - 24))
            draw.rounded_rectangle([x0 - 1, cy - note_h // 2 - 1, x1 + 1, cy + note_h // 2 + 1], radius=3, fill=TEXT_FG, outline=accent, width=1)

    if len(d_pts) >= 2:
        draw.line(d_pts, fill=TEAL, width=3)
    pr_x = rx0 + 6 + int((t / clip_sec) * (rx1 - rx0 - 12))
    vx = rx0 + 10 + int((t / clip_sec) * (rx1 - rx0 - 20))
    draw.line([(pr_x, ry0 + 2), (pr_x, ry1 - 2)], fill=TEXT_FG, width=2)
    draw.line([(vx, vy0 + 24), (vx, vy1 - 8)], fill=TEXT_FG, width=2)
    draw.line([(vx, dy0 + 24), (vx, dy1 - 8)], fill=TEXT_FG, width=2)
    if max_active_vel > 0:
        draw.text((rx1 - 140, vy0 + 6), f"STRIKE: {max_active_vel:3d} / 127", font=F_SMALL_B, fill=accent)
    draw.text((rx1 - 140, dy0 + 6), f"SHIFT: {cur_delay_ms:+5.0f} ms", font=F_SMALL_B, fill=TEAL)
    return im


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    logo = _load_logo(216)
    logo_sm = _load_logo(50)

    segments: list[dict[str, Any]] = [
        {"kind": "intro", "dur": 3.0},
        {"kind": "trans", "dur": 1.1, "tag": "PART 1  |  SAME PEDAL", "title": "Bach Prelude in C (BWV 846)", "subtitle": "Baroque Touch vs Romantic Touch (38 identical CC64 events)", "accent": COOL},
        {"kind": "clip", "tag": "bach_touch_baroque_samepedal", "clip_sec": 15.0, "piece_title": "Bach Prelude in C (BWV 846)", "badge": "Baroque Touch", "ckpt_label": "piano-touch-baroque", "voicing_txt": "Solo line", "desc": "Crisp poised 16th note strikes, steady pulse (p90 IOI shift 7.4 ms)", "right_footer": "Part 1 of 3: Same Pedal Proof", "accent": COOL},
        {"kind": "clip", "tag": "bach_touch_romantic_samepedal", "clip_sec": 15.0, "piece_title": "Bach Prelude in C (BWV 846)", "badge": "Romantic Touch", "ckpt_label": "piano-touch-romantic", "voicing_txt": "Solo line", "desc": "Expressive agogic breathing (p90 IOI 27.9 ms, 3.8x) and dynamic swells", "right_footer": "Part 1 of 3: Same Pedal Proof", "accent": ORANGE},
        {"kind": "trans", "dur": 1.1, "tag": "PART 2  |  SAME PEDAL", "title": "Schumann Traumerei (Op. 15 No. 7)", "subtitle": "Single Pianist Yarden vs Huang (102 identical CC64 events)", "accent": ORANGE},
        {"kind": "clip", "tag": "traumerei_touch_yarden_samepedal", "clip_sec": 18.0, "piece_title": "Schumann Traumerei (Op. 15 No. 7)", "badge": "Single Pianist: Yarden", "ckpt_label": "piano-touch-yarden", "voicing_txt": "+12.1 mel vs acc", "desc": "Singing agogic breath on leaps (p90 IOI 73.3 ms), lush finger legato (+86 ms)", "right_footer": "Part 2 of 3: Single Pianist", "accent": CORAL},
        {"kind": "clip", "tag": "traumerei_touch_huang_samepedal", "clip_sec": 18.0, "piece_title": "Schumann Traumerei (Op. 15 No. 7)", "badge": "Single Pianist: Huang", "ckpt_label": "piano-touch-huang", "voicing_txt": "+12.0 mel vs acc", "desc": "Crisper virtuoso release (978 ms avg), tighter forward lean (p90 IOI 54.8 ms)", "right_footer": "Part 2 of 3: Single Pianist", "accent": RED},
        {"kind": "trans", "dur": 1.1, "tag": "PART 3  |  SAME PEDAL", "title": "Satie Gymnopedie No. 1", "subtitle": "Baroque Touch vs Impressionist Touch (32 identical CC64 events)", "accent": GOLD},
        {"kind": "clip", "tag": "satie_touch_baroque_samepedal", "clip_sec": 16.0, "piece_title": "Satie Gymnopedie No. 1", "badge": "Baroque Touch", "ckpt_label": "piano-touch-baroque", "voicing_txt": "+3.18 mel vs acc", "desc": "Bright separated soprano above chords, steady pulse (p90 IOI 29.0 ms)", "right_footer": "Part 3 of 3: Impressionist", "accent": COOL},
        {"kind": "clip", "tag": "satie_touch_impressionist_samepedal", "clip_sec": 16.0, "piece_title": "Satie Gymnopedie No. 1", "badge": "Impressionist Touch", "ckpt_label": "piano-touch-impressionist", "voicing_txt": "-0.76 blended", "desc": "Watercolor Debussy/Ravel blend with dreamy agogic float (p90 IOI 83.4 ms)", "right_footer": "Part 3 of 3: Impressionist", "accent": GOLD},
        {"kind": "outro", "dur": 4.2},
    ]

    cache: dict[str, np.ndarray] = {}
    audio_chunks: list[np.ndarray] = []
    for seg in segments:
        if seg["kind"] == "clip":
            entry = data[seg["tag"]]
            dur = float(seg["clip_sec"])
            buf = render_piano_audio(
                entry["notes"], entry["cc64"], SALAMANDER_DIR, dur,
                sr=SR, reverb_wet=0.16, reverb_dry=0.96, tail_fade_s=0.65, sample_cache=cache,
            )
            buf = apply_master_limiter(match_active_rms(buf, target_rms=0.095), max_peak=0.88)
            audio_chunks.append(buf)
        else:
            audio_chunks.append(np.zeros((int(round(float(seg["dur"]) * SR)), 2), dtype=np.float32))
    full_audio = np.concatenate(audio_chunks, axis=0)
    with wave.open(str(WAV_PATH), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((np.clip(full_audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())

    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:0",
            "-i", str(WAV_PATH),
            "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", str(SR),
            "-movflags", "+faststart", "-shortest", str(MP4_PATH),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    total_frames = 0
    for seg in segments:
        if seg["kind"] in ("intro", "trans", "outro"):
            if seg["kind"] == "intro":
                fb = _intro_frame(logo).tobytes()
            elif seg["kind"] == "trans":
                fb = _trans_frame(seg["tag"], seg["title"], seg["subtitle"], seg["accent"]).tobytes()
            else:
                fb = _outro_frame(logo).tobytes()
            nf = int(round(float(seg["dur"]) * FPS))
            for _ in range(nf):
                proc.stdin.write(fb)
            total_frames += nf
        else:
            entry = data[seg["tag"]]
            base, geo = _make_clip_bg(seg, entry, logo_sm)
            dur = float(seg["clip_sec"])
            nf = int(round(dur * FPS))
            for fi in range(nf):
                proc.stdin.write(_draw_overlay(base, geo, min(dur, fi / FPS)).tobytes())
            total_frames += nf
            print(f"Rendered segment {seg['tag']} ({nf} frames)")
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    print(f"Saved {MP4_PATH} ({MP4_PATH.stat().st_size / (1024*1024):.2f} MB, {total_frames / FPS:.1f}s)")


if __name__ == "__main__":
    main()

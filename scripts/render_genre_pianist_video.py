"""Render the Mistral styled Genre & Single Pianist showcase video for Timestral 5M.

Showcases:
  Part 1: Same score, two historical eras (Bach Prelude in C, BWV 846: Baroque vs Romantic)
  Part 2: Single pianist specialists vs multi pianist (Schumann Traumerei: Concert vs Yarden vs Huang)
  Part 3: Impressionist control (Satie Gymnopedie No. 1: Baroque vs Impressionist)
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
DATA_PATH = REPO_DIR / "results" / "trumpet_demo_data.json"
LOGO_PATH = REPO_DIR / "docs" / "assets" / "logo.png"
VIDEO_DIR = REPO_DIR / "demo" / "video"
MP4_PATH = VIDEO_DIR / "mistral_genre_and_pianist_showcase.mp4"
WAV_PATH = Path("/tmp/mistral_genre_pianist_audio.wav")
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

INTRO_SEC = 2.8
TRANS_SEC = 1.0
OUTRO_SEC = 4.2


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ]
    for c in candidates:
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
F_MONO = _load_font(15, bold=True)


def _draw_ribbon(draw: ImageDraw.ImageDraw, y0: int = 0, band_h: int = 3) -> None:
    for i, col in enumerate(MISTRAL_BANDS):
        draw.rectangle([0, y0 + i * band_h, W, y0 + (i + 1) * band_h], fill=col)


def _draw_footer(draw: ImageDraw.ImageDraw, right_text: str = "") -> None:
    draw.line([(40, H - 40), (W - 40, H - 40)], fill=BORDER, width=1)
    draw.text((40, H - 30), f"{GITHUB_TIMESTRAL}   |   {GITHUB_SHEET2MIDI}", font=F_SMALL, fill=TEXT_MUTED)
    if right_text:
        bb = draw.textbbox((0, 0), right_text, font=F_SMALL)
        tw = bb[2] - bb[0]
        draw.text((W - 40 - tw, H - 30), right_text, font=F_SMALL, fill=TEXT_MUTED)


def _load_logo(max_h: int) -> Image.Image | None:
    if not LOGO_PATH.is_file():
        return None
    img = Image.open(LOGO_PATH).convert("RGBA")
    scale = max_h / max(1, img.height)
    return img.resize((max(1, int(img.width * scale)), max_h), Image.Resampling.LANCZOS)


def _cc64_at(cc64: list[list[float]], t: float) -> float:
    val = 0.0
    for tc, v in cc64:
        if tc <= t:
            val = float(v)
        else:
            break
    return val


def _render_intro_frame(logo: Image.Image | None) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    _draw_ribbon(draw, 0, 4)
    if logo is not None:
        lx = (W - logo.width) // 2
        im.paste(logo, (lx, 96), logo)
    title = "Timestral 5M: Genre and Single Pianist Specialists"
    bb = draw.textbbox((0, 0), title, font=F_TITLE)
    draw.text(((W - (bb[2] - bb[0])) // 2, 340), title, font=F_TITLE, fill=TEXT_FG)
    sub = "Real concert pianist ASAP Disklavier training across 4 eras and 2 solo artists"
    bb2 = draw.textbbox((0, 0), sub, font=F_H2)
    draw.text(((W - (bb2[2] - bb2[0])) // 2, 404), sub, font=F_H2, fill=AMBER)

    chips = [
        ("Part 1", "Bach BWV 846: Baroque vs Romantic", COOL),
        ("Part 2", "Schumann Traumerei: Concert vs Yarden vs Huang", ORANGE),
        ("Part 3", "Satie Gymnopedie No. 1: Baroque vs Impressionist", GOLD),
    ]
    y = 472
    for label, desc, col in chips:
        draw.rounded_rectangle([240, y, W - 240, y + 48], radius=10, fill=CARD, outline=BORDER, width=1)
        draw.rounded_rectangle([254, y + 10, 340, y + 38], radius=6, fill=col)
        draw.text((266, y + 14), label, font=F_SMALL_B, fill=BG)
        draw.text((358, y + 13), desc, font=F_BODY, fill=TEXT_FG)
        y += 60
    _draw_footer(draw, "Zero unintended chord spread (0.00 ms)")
    return im


def _render_trans_frame(part_tag: str, title: str, subtitle: str, accent: tuple[int, int, int]) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    _draw_ribbon(draw, 0, 4)
    draw.rounded_rectangle([W // 2 - 90, 220, W // 2 + 90, 256], radius=18, fill=accent)
    bb_p = draw.textbbox((0, 0), part_tag, font=F_SMALL_B)
    draw.text(((W - (bb_p[2] - bb_p[0])) // 2, 229), part_tag, font=F_SMALL_B, fill=BG)
    bb_t = draw.textbbox((0, 0), title, font=F_TITLE)
    draw.text(((W - (bb_t[2] - bb_t[0])) // 2, 290), title, font=F_TITLE, fill=TEXT_FG)
    bb_s = draw.textbbox((0, 0), subtitle, font=F_H2)
    draw.text(((W - (bb_s[2] - bb_s[0])) // 2, 355), subtitle, font=F_H2, fill=TEXT_MUTED)
    _draw_footer(draw)
    return im


def _render_outro_frame(logo: Image.Image | None) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    _draw_ribbon(draw, 0, 4)
    if logo is not None:
        small = logo.resize((max(1, int(logo.width * 0.65)), max(1, int(logo.height * 0.65))), Image.Resampling.LANCZOS)
        im.paste(small, ((W - small.width) // 2, 56), small)
    head = "Key Quantitative Results"
    bb = draw.textbbox((0, 0), head, font=F_TITLE)
    draw.text(((W - (bb[2] - bb[0])) // 2, 220), head, font=F_TITLE, fill=TEXT_FG)

    cards = [
        ("4 Era Data Separation", "Baroque CC64 0.19  |  Classical 0.39  |  Romantic 0.66  |  Impressionist 0.75", GOLD),
        ("Single Pianist Capture", "Huang beats base on Beethoven 26.2 (0.1329 vs 0.1347) and 4 era val", ORANGE),
        ("Clean Chord Alignment", "0.00 ms unintended spread across all 9 new specialist demo MIDIs", COOL),
        ("Open Weights Included", "6 new 20 MB specialist checkpoints in checkpoints/ ready to run on CPU", AMBER),
    ]
    y = 292
    for title, line, col in cards:
        draw.rounded_rectangle([140, y, W - 140, y + 66], radius=12, fill=CARD, outline=BORDER, width=1)
        draw.rectangle([140, y, 148, y + 66], fill=col)
        draw.text((168, y + 10), title, font=F_H2, fill=TEXT_FG)
        draw.text((168, y + 36), line, font=F_BODY, fill=TEXT_MUTED)
        y += 80

    _draw_footer(draw, "Mistral Timestral 5M Musicality")
    return im


def _make_clip_background(spec: dict[str, Any], variant: dict[str, Any], logo_small: Image.Image | None) -> tuple[Image.Image, dict[str, Any]]:
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    _draw_ribbon(draw, 0, 3)

    accent = spec["accent"]
    if logo_small is not None:
        im.paste(logo_small, (40, 24), logo_small)
    tx = 112 if logo_small is not None else 40
    draw.text((tx, 26), spec["piece_title"], font=F_H1, fill=TEXT_FG)
    draw.text((tx, 58), spec["desc"], font=F_SMALL, fill=TEXT_MUTED)

    # Specialist badge top right
    badge = spec["badge"]
    bb = draw.textbbox((0, 0), badge, font=F_H2)
    bw = bb[2] - bb[0] + 36
    draw.rounded_rectangle([W - 40 - bw, 28, W - 40, 68], radius=20, fill=accent)
    draw.text((W - 40 - bw + 18, 37), badge, font=F_H2, fill=BG)

    # Stats bar
    clip_sec = float(spec["clip_sec"])
    notes = [n for n in variant["notes"] if n[0] <= clip_sec]
    cc64 = variant["cc64"]
    cc_vals = [c[1] for c in cc64 if c[0] <= clip_sec]
    cc_mean = float(np.mean(cc_vals)) if cc_vals else 0.0
    vels = [n[3] for n in notes]
    v_min, v_max = (min(vels), max(vels)) if vels else (0, 0)

    stat_y = 92
    stats = [
        ("CHECKPOINT", spec["ckpt_label"], TEXT_FG),
        ("MEAN CC64 PEDAL", f"{cc_mean:.1f} / 127", accent),
        ("VELOCITY RANGE", f"{v_min} to {v_max}", TEXT_FG),
        ("TEMPO RANGE", f"{variant['bpm_min']:.1f} to {variant['bpm_max']:.1f} BPM", TEXT_FG),
        ("CHORD SPREAD", "0.00 ms", GOLD),
    ]
    cw = (W - 80 - 16 * (len(stats) - 1)) // len(stats)
    for i, (k, v, col) in enumerate(stats):
        x0 = 40 + i * (cw + 16)
        draw.rounded_rectangle([x0, stat_y, x0 + cw, stat_y + 52], radius=8, fill=CARD, outline=BORDER, width=1)
        draw.text((x0 + 12, stat_y + 8), k, font=_load_font(11, bold=True), fill=TEXT_MUTED)
        draw.text((x0 + 12, stat_y + 26), v, font=F_MONO, fill=col)

    # Piano roll area
    rx0, ry0, rx1, ry1 = 40, 162, W - 40, 502
    draw.rounded_rectangle([rx0, ry0, rx1, ry1], radius=10, fill=CARD_ALT, outline=BORDER, width=1)
    pitches = [n[2] for n in notes]
    p_lo = (min(pitches) - 3) if pitches else 48
    p_hi = (max(pitches) + 3) if pitches else 84
    p_span = max(12, p_hi - p_lo)

    for g in range(1, 8):
        gx = rx0 + int((rx1 - rx0) * g / 8)
        draw.line([(gx, ry0 + 1), (gx, ry1 - 1)], fill=GRID_LINE, width=1)
    for p in range(p_lo, p_hi + 1):
        if p % 12 == 0:
            gy = ry1 - int((p - p_lo) / p_span * (ry1 - ry0 - 20)) - 10
            draw.line([(rx0 + 1, gy), (rx1 - 1, gy)], fill=GRID_LINE, width=1)

    # Draw static base notes softly
    note_h = max(4, min(14, int((ry1 - ry0 - 24) / p_span)))
    for n in notes:
        t0, t1, pitch, vel = float(n[0]), min(clip_sec, float(n[1])), int(n[2]), int(n[3])
        x0 = rx0 + 6 + int((t0 / clip_sec) * (rx1 - rx0 - 12))
        x1 = max(x0 + 3, rx0 + 6 + int((t1 / clip_sec) * (rx1 - rx0 - 12)))
        cy = ry1 - 12 - int(((pitch - p_lo) / p_span) * (ry1 - ry0 - 24))
        bright = 0.35 + 0.65 * max(0.0, min(1.0, (vel - 24) / 76.0))
        col = tuple(int(c * bright * 0.65 + 24 * (1 - bright)) for c in accent)
        draw.rounded_rectangle([x0, cy - note_h // 2, x1, cy + note_h // 2], radius=3, fill=col)

    # CC64 Pedal depth lane
    py0, py1 = 520, 660
    draw.rounded_rectangle([rx0, py0, rx1, py1], radius=10, fill=CARD_ALT, outline=BORDER, width=1)
    draw.text((rx0 + 14, py0 + 8), "CONTINUOUS CC64 SUSTAIN PEDAL DEPTH", font=_load_font(12, bold=True), fill=TEXT_MUTED)
    for frac_lbl in (0.25, 0.5, 0.75):
        gy = py1 - 14 - int(frac_lbl * (py1 - py0 - 42))
        draw.line([(rx0 + 10, gy), (rx1 - 10, gy)], fill=GRID_LINE, width=1)

    # Pre draw full pedal silhouette faintly
    pts = []
    n_px = rx1 - rx0 - 20
    for i in range(0, n_px + 1, 3):
        t = (i / n_px) * clip_sec
        val = _cc64_at(cc64, t) / 127.0
        px = rx0 + 10 + i
        py = py1 - 14 - int(val * (py1 - py0 - 42))
        pts.append((px, py))
    if len(pts) >= 2:
        poly = [(rx0 + 10, py1 - 14)] + pts + [(rx1 - 10, py1 - 14)]
        dim = tuple(int(c * 0.22 + 22 * 0.78) for c in accent)
        draw.polygon(poly, fill=dim)
        draw.line(pts, fill=tuple(int(c * 0.55) for c in accent), width=2)

    _draw_footer(draw, spec["right_footer"])
    geo = {
        "rx0": rx0, "ry0": ry0, "rx1": rx1, "ry1": ry1,
        "py0": py0, "py1": py1, "p_lo": p_lo, "p_hi": p_hi,
        "p_span": p_span, "note_h": note_h, "notes": notes, "cc64": cc64,
        "clip_sec": clip_sec, "accent": accent,
    }
    return im, geo


def _draw_dynamic_overlay(base: Image.Image, geo: dict[str, Any], t: float) -> Image.Image:
    im = base.copy()
    draw = ImageDraw.Draw(im)
    rx0, ry0, rx1, ry1 = geo["rx0"], geo["ry0"], geo["rx1"], geo["ry1"]
    py0, py1 = geo["py0"], geo["py1"]
    clip_sec = geo["clip_sec"]
    accent = geo["accent"]
    p_lo, p_span, note_h = geo["p_lo"], geo["p_span"], geo["note_h"]

    # Highlight active notes
    for n in geo["notes"]:
        t0, t1, pitch, vel = float(n[0]), float(n[1]), int(n[2]), int(n[3])
        if t0 <= t <= t1:
            x0 = rx0 + 6 + int((t0 / clip_sec) * (rx1 - rx0 - 12))
            x1 = max(x0 + 4, rx0 + 6 + int((min(clip_sec, t1) / clip_sec) * (rx1 - rx0 - 12)))
            cy = ry1 - 12 - int(((pitch - p_lo) / p_span) * (ry1 - ry0 - 24))
            draw.rounded_rectangle([x0 - 1, cy - note_h // 2 - 1, x1 + 1, cy + note_h // 2 + 1], radius=3, fill=TEXT_FG, outline=accent, width=1)

    # Highlight CC64 curve up to t
    play_x = rx0 + 10 + int((t / clip_sec) * (rx1 - rx0 - 20))
    pts = []
    step = 4
    for px in range(rx0 + 10, play_x + 1, step):
        tt = ((px - (rx0 + 10)) / max(1, rx1 - rx0 - 20)) * clip_sec
        val = _cc64_at(geo["cc64"], tt) / 127.0
        py = py1 - 14 - int(val * (py1 - py0 - 42))
        pts.append((px, py))
    cur_cc = _cc64_at(geo["cc64"], t)
    if len(pts) >= 2:
        draw.line(pts, fill=accent, width=3)
    cy_cc = py1 - 14 - int((cur_cc / 127.0) * (py1 - py0 - 42))
    draw.ellipse([play_x - 5, cy_cc - 5, play_x + 5, cy_cc + 5], fill=TEXT_FG, outline=accent, width=2)
    draw.text((rx1 - 138, py0 + 8), f"CC64: {int(round(cur_cc)):3d} / 127", font=F_MONO, fill=accent)

    # Playhead across piano roll and pedal lane
    pr_x = rx0 + 6 + int((t / clip_sec) * (rx1 - rx0 - 12))
    draw.line([(pr_x, ry0 + 2), (pr_x, ry1 - 2)], fill=TEXT_FG, width=2)
    draw.line([(play_x, py0 + 28), (play_x, py1 - 10)], fill=TEXT_FG, width=2)
    return im


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    logo = _load_logo(220)
    logo_small = _load_logo(50)

    segments: list[dict[str, Any]] = [
        {"kind": "intro", "dur": INTRO_SEC},
        {"kind": "trans", "dur": TRANS_SEC, "tag": "PART 1", "title": "Same Score, Two Historical Eras", "subtitle": "Bach Prelude in C (BWV 846): Baroque vs Romantic Specialist", "accent": COOL},
        {"kind": "clip", "score": "bach_bwv846", "var": "era_baroque", "clip_sec": 15.0, "reverb": 0.14, "piece_title": "Bach Prelude in C (BWV 846)", "badge": "Baroque Specialist", "ckpt_label": "piano-era-baroque", "desc": "Crisp dry pedal, poised steady pulse, clear sixteenth note articulation", "right_footer": "Part 1 of 3: Genre Control", "accent": COOL},
        {"kind": "clip", "score": "bach_bwv846", "var": "era_romantic", "clip_sec": 15.0, "reverb": 0.18, "piece_title": "Bach Prelude in C (BWV 846)", "badge": "Romantic Specialist (Swap)", "ckpt_label": "piano-era-romantic", "desc": "Exact same Bach notes reimagined with lush Romantic half pedaling and rubato", "right_footer": "Part 1 of 3: Genre Control", "accent": ORANGE},
        {"kind": "trans", "dur": TRANS_SEC, "tag": "PART 2", "title": "Single Pianist vs Multi Pianist", "subtitle": "Schumann Traumerei (Op. 15 No. 7): Concert vs Yarden vs Huang", "accent": ORANGE},
        {"kind": "clip", "score": "traumerei", "var": "finetuned_concert", "clip_sec": 18.0, "reverb": 0.18, "piece_title": "Schumann Traumerei (Op. 15 No. 7)", "badge": "Multi Pianist Base", "ckpt_label": "piano-concert", "desc": "Trained on 385 ASAP performances across many pianists", "right_footer": "Part 2 of 3: Single Pianist", "accent": AMBER},
        {"kind": "clip", "score": "traumerei", "var": "yarden_romantic", "clip_sec": 18.0, "reverb": 0.18, "piece_title": "Schumann Traumerei (Op. 15 No. 7)", "badge": "Single Pianist: Yarden", "ckpt_label": "piano-yarden", "desc": "One real concert pianist (Kreisleriana, Chopin, Haydn); zero Traumerei leakage", "right_footer": "Part 2 of 3: Single Pianist", "accent": CORAL},
        {"kind": "clip", "score": "traumerei", "var": "huang_romantic", "clip_sec": 18.0, "reverb": 0.18, "piece_title": "Schumann Traumerei (Op. 15 No. 7)", "badge": "Single Pianist: Huang", "ckpt_label": "piano-huang", "desc": "One real concert pianist (Liszt, Beethoven, Chopin); beats base on Beethoven 26.2", "right_footer": "Part 2 of 3: Single Pianist", "accent": RED},
        {"kind": "trans", "dur": TRANS_SEC, "tag": "PART 3", "title": "Impressionist Control", "subtitle": "Satie Gymnopedie No. 1: Baroque vs Impressionist Specialist", "accent": GOLD},
        {"kind": "clip", "score": "satie_gym1", "var": "era_baroque", "clip_sec": 16.0, "reverb": 0.14, "piece_title": "Satie Gymnopedie No. 1", "badge": "Baroque Specialist (Swap)", "ckpt_label": "piano-era-baroque", "desc": "Dry detached pedal and restrained pulse on the exact same Satie score", "right_footer": "Part 3 of 3: Impressionist", "accent": COOL},
        {"kind": "clip", "score": "satie_gym1", "var": "era_impressionist", "clip_sec": 16.0, "reverb": 0.22, "piece_title": "Satie Gymnopedie No. 1", "badge": "Impressionist Specialist", "ckpt_label": "piano-era-impressionist", "desc": "Atmospheric half pedal wash, soft accompaniment, floating phrase breathing", "right_footer": "Part 3 of 3: Impressionist", "accent": GOLD},
        {"kind": "outro", "dur": OUTRO_SEC},
    ]

    # Step 1: Synthesize master audio buffer
    sample_cache: dict[str, np.ndarray] = {}
    audio_chunks: list[np.ndarray] = []
    for seg in segments:
        if seg["kind"] == "clip":
            v = data[seg["score"]]["variants"][seg["var"]]
            dur = float(seg["clip_sec"])
            buf = render_piano_audio(
                v["notes"], v["cc64"], SALAMANDER_DIR, dur,
                sr=SR, reverb_wet=float(seg["reverb"]), reverb_dry=0.96, tail_fade_s=0.65,
                sample_cache=sample_cache,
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

    # Step 2: Stream RGB frames straight into ffmpeg H.264 + AAC
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:0",
        "-i", str(WAV_PATH),
        "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", str(SR),
        "-movflags", "+faststart", "-shortest", str(MP4_PATH),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    total_frames = 0
    for seg in segments:
        if seg["kind"] == "intro":
            frame_bytes = _render_intro_frame(logo).tobytes()
            n_f = int(round(float(seg["dur"]) * FPS))
            for _ in range(n_f):
                proc.stdin.write(frame_bytes)
            total_frames += n_f
        elif seg["kind"] == "trans":
            frame_bytes = _render_trans_frame(seg["tag"], seg["title"], seg["subtitle"], seg["accent"]).tobytes()
            n_f = int(round(float(seg["dur"]) * FPS))
            for _ in range(n_f):
                proc.stdin.write(frame_bytes)
            total_frames += n_f
        elif seg["kind"] == "outro":
            frame_bytes = _render_outro_frame(logo).tobytes()
            n_f = int(round(float(seg["dur"]) * FPS))
            for _ in range(n_f):
                proc.stdin.write(frame_bytes)
            total_frames += n_f
        else:
            v = data[seg["score"]]["variants"][seg["var"]]
            base_im, geo = _make_clip_background(seg, v, logo_small)
            dur = float(seg["clip_sec"])
            n_f = int(round(dur * FPS))
            for fi in range(n_f):
                t = min(dur, fi / FPS)
                proc.stdin.write(_draw_dynamic_overlay(base_im, geo, t).tobytes())
            total_frames += n_f
            print(f"Rendered segment {seg['score']} / {seg['var']} ({n_f} frames)")

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {rc}")
    size_mb = MP4_PATH.stat().st_size / (1024 * 1024)
    print(f"Saved {MP4_PATH} ({size_mb:.2f} MB, {total_frames / FPS:.1f}s, {total_frames} frames)")


if __name__ == "__main__":
    main()

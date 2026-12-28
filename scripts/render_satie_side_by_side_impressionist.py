"""True split screen side by side showcase: Satie Gymnopedie No. 1 (Original Raw MIDI vs Timestral 5M V4 Impressionist).

Usage:
  python render_satie_side_by_side_impressionist.py --export-audio
  python render_satie_side_by_side_impressionist.py --render-video --pedal-mode learned
"""

from __future__ import annotations

import argparse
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
from sheet2midi.midi.smf import parse_midi, verify_midi, write_midi  # noqa: E402
from sheet2midi.realize.performance import RealizedNote, RealizedPerformance, RealizedTrack, realize_score  # noqa: E402
from sheet2midi.realize.timeline import build_play_notes, unroll_part_measures  # noqa: E402
from sheet2midi.realize.timestral_curves import load_timestral_forecaster  # noqa: E402
from sheet2midi.schema import ScoreIR  # noqa: E402

REPO_DIR = Path(__file__).resolve().parents[1]
SCORE_PATH = REPO_DIR / "examples" / "satie_gymnopedie_1.json"
CKPT_IMP = REPO_DIR / "checkpoints" / "piano-touch-impressionist"
LOGO_PATH = REPO_DIR / "docs" / "assets" / "logo.png"
MIDI_DIR = REPO_DIR / "demo" / "midi"
AUDIO_DIR = REPO_DIR / "demo" / "audio"
VIDEO_DIR = REPO_DIR / "demo" / "video"
MP4_PATH = VIDEO_DIR / "satie_original_vs_impressionist.mp4"
WAV_PATH = Path("/tmp/satie_sbs_imp_audio.wav")
PREVIEW_PNG = Path("/tmp/satie_sbs_preview.png")
DATA_CACHE = Path("/tmp/satie_sbs_imp_data.json")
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
PPQ = 960
FULL_CLIP_SEC = 39.5
VIDEO_CLIP_SEC = 29.0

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
STONE = (176, 166, 156)
GOLD = (255, 216, 0)
AMBER = (255, 175, 0)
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


F_TITLE = _load_font(36, bold=True)
F_H1 = _load_font(24, bold=True)
F_H2 = _load_font(19, bold=True)
F_BODY = _load_font(16, bold=False)
F_SMALL = _load_font(13, bold=False)
F_SMALL_B = _load_font(13, bold=True)
F_TINY_B = _load_font(11, bold=True)
F_MONO = _load_font(14, bold=True)


def _t2s(tick: int, ppq: int, tempos: list[tuple[int, float]]) -> float:
    ch = sorted(tempos, key=lambda x: x[0]) if tempos else [(0, 74.0)]
    if ch[0][0] > 0:
        ch.insert(0, (0, 74.0))
    sec = 0.0
    for i, (et, bpm) in enumerate(ch):
        if et >= tick:
            break
        nt = ch[i + 1][0] if i + 1 < len(ch) else tick
        se = min(tick, nt)
        if se > et:
            sec += ((se - et) / ppq) * (60.0 / max(1.0, float(bpm)))
    return sec


def _build_raw_satie(score: ScoreIR) -> RealizedPerformance:
    """Flat velocity 64, fixed 74.0 BPM, zero sustain pedal, zero voicing or rubato."""
    part = score.parts[0]
    unr = unroll_part_measures(part.measures)
    pns, _ = build_play_notes(part, unr)
    bpm = 74.0
    notes = [
        RealizedNote(
            tick_on=int(round(float(pn.onset) * PPQ)),
            tick_off=int(round(float(pn.onset + pn.duration) * PPQ)),
            channel=0,
            pitch=int(pn.pitch.midi),
            velocity=64,
        )
        for pn in sorted(pns, key=lambda x: (x.onset, x.pitch.midi))
    ]
    max_tick = max(n.tick_off for n in notes)
    dur_s = (max_tick / PPQ) * (60.0 / bpm)
    return RealizedPerformance(
        title="Satie Gymnopedie No. 1 (Original Raw MIDI)",
        ppq=PPQ,
        total_ticks=max_tick,
        duration_seconds=dur_s,
        tempo_events=[(0, bpm)],
        time_sigs=[(0, 3, 4)],
        key_sigs=[(0, 2, 0)],
        markers=[],
        tracks=[RealizedTrack(name=part.name, channel=0, program=0, profile_name="piano", notes=notes, ccs=[], lyrics=[])],
    )


def _perf_to_entry(perf: RealizedPerformance, base_secs: list[float] | None, base_ticks: list[int] | None) -> dict[str, Any]:
    ppq = perf.ppq
    tempos = perf.tempo_events
    ns = sorted(perf.tracks[0].notes, key=lambda x: (x.tick_on, x.pitch))
    notes_out: list[list[Any]] = []
    by_bt: dict[int, list[float]] = {}
    inversions = 0
    for i, n in enumerate(ns):
        t_on = _t2s(n.tick_on, ppq, tempos)
        t_off = _t2s(n.tick_off, ppq, tempos)
        d_ms = ((t_on - base_secs[i]) * 1000.0) if base_secs is not None else 0.0
        if base_ticks is not None:
            by_bt.setdefault(base_ticks[i], []).append(t_on)
        notes_out.append([round(t_on, 4), round(t_off, 4), int(n.pitch), int(n.velocity), round(d_ms, 2)])
    cc64 = [[round(_t2s(c.tick, ppq, tempos), 4), int(c.value)] for c in sorted(perf.tracks[0].ccs, key=lambda x: x.tick) if c.controller == 64]
    spread = max((max(ts) - min(ts)) * 1000.0 for ts in by_bt.values() if len(ts) > 1) if any(len(ts) > 1 for ts in by_bt.values()) else 0.0
    vels = [n[3] for n in notes_out]
    bpms = [float(b) for _, b in tempos]
    by_on: dict[int, list[tuple[int, int]]] = {}
    for n in ns:
        by_on.setdefault(n.tick_on, []).append((n.pitch, n.velocity))
    mels, accs = [], []
    for g in by_on.values():
        if len(g) >= 2:
            sg = sorted(g, key=lambda x: x[0])
            mels.append(sg[-1][1])
            accs.extend(x[1] for x in sg[:-1])
    v_gap = round(float(np.mean(mels) - np.mean(accs)), 2) if (mels and accs) else 0.0
    return {
        "notes": notes_out,
        "cc64": cc64,
        "total_notes": len(notes_out),
        "duration_s": round(float(perf.duration_seconds), 2),
        "vel_min": min(vels),
        "vel_max": max(vels),
        "vel_std": round(float(np.std(vels)), 2),
        "uniq_vel": len(set(vels)),
        "voicing_gap": v_gap,
        "bpm_min": round(min(bpms), 1),
        "bpm_max": round(max(bpms), 1),
        "cc64_count": len(cc64),
        "cc64_mean": round(float(np.mean([c[1] for c in cc64])), 1) if cc64 else 0.0,
        "chord_spread_ms": round(spread, 2),
        "inversions": inversions,
    }


def _export_mp3(notes: list[list[Any]], cc64: list[list[float]], clip_sec: float, rev_wet: float, dest: Path, cache: dict[str, np.ndarray]) -> None:
    buf = render_piano_audio(notes, cc64, SALAMANDER_DIR, clip_sec, sr=SR, reverb_wet=rev_wet, reverb_dry=0.96, tail_fade_s=0.9, sample_cache=cache)
    buf = apply_master_limiter(match_active_rms(buf, target_rms=0.095), max_peak=0.88)
    pcm = (buf * 32767.0).astype("<i2").tobytes()
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "s16le", "-ar", str(SR), "-ac", "2", "-i", "pipe:0", "-codec:a", "libmp3lame", "-b:a", "192k", str(dest)],
        input=pcm,
        check=True,
    )


def stage_export_audio() -> None:
    score = ScoreIR.load_json(SCORE_PATH)
    MIDI_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    raw_perf = _build_raw_satie(score)
    raw_bytes = write_midi(raw_perf, MIDI_DIR / "satie_gym1_original_raw.mid")
    assert not verify_midi(parse_midi(raw_bytes))

    raw_ns = sorted(raw_perf.tracks[0].notes, key=lambda x: (x.tick_on, x.pitch))
    base_secs = [_t2s(n.tick_on, raw_perf.ppq, raw_perf.tempo_events) for n in raw_ns]
    base_ticks = [n.tick_on for n in raw_ns]
    raw_entry = _perf_to_entry(raw_perf, None, None)

    fc = load_timestral_forecaster(str(CKPT_IMP), device="cpu")
    imp_learned = realize_score(
        score, ppq=PPQ, default_bpm=74.0,
        curve_model=str(CKPT_IMP), curve_forecaster=fc,
        curve_strength=1.0, curve_anchor=0.08, curve_rubato=1.0,
        curve_genre="impressionist", curve_piano_touch_v4=True,
        curve_agogic_delay=1.0, curve_use_learned_pedal=True, curve_hand_asynchrony=0.0,
    )
    imp_barline = realize_score(
        score, ppq=PPQ, default_bpm=74.0,
        curve_model=str(CKPT_IMP), curve_forecaster=fc,
        curve_strength=1.0, curve_anchor=0.08, curve_rubato=1.0,
        curve_genre="impressionist", curve_piano_touch_v4=True,
        curve_agogic_delay=1.0, curve_use_learned_pedal=False, curve_hand_asynchrony=0.0,
    )
    for name, pf in (("learned", imp_learned), ("barline", imp_barline)):
        b = write_midi(pf, MIDI_DIR / f"satie_gym1_impressionist_v4_{name}.mid")
        assert not verify_midi(parse_midi(b))

    el = _perf_to_entry(imp_learned, base_secs, base_ticks)
    eb = _perf_to_entry(imp_barline, base_secs, base_ticks)
    for lbl, ent in (("raw", raw_entry), ("imp_learned", el), ("imp_barline", eb)):
        assert ent["total_notes"] == 83, f"Expected 83 notes for {lbl}, got {ent['total_notes']}"
        print(
            f"  {lbl:12s} | notes={ent['total_notes']} | vel={ent['vel_min']}..{ent['vel_max']} (std={ent['vel_std']}, uniq={ent['uniq_vel']}) "
            f"| gap={ent['voicing_gap']:+.2f} | bpm={ent['bpm_min']}..{ent['bpm_max']} "
            f"| cc64={ent['cc64_count']} (mean={ent['cc64_mean']}) | spread={ent['chord_spread_ms']:.2f}ms"
        )

    cache: dict[str, np.ndarray] = {}
    _export_mp3(raw_entry["notes"], raw_entry["cc64"], FULL_CLIP_SEC, 0.16, AUDIO_DIR / "satie_original_raw_midi.mp3", cache)
    _export_mp3(el["notes"], el["cc64"], FULL_CLIP_SEC, 0.18, AUDIO_DIR / "satie_impressionist_v4_learned_pedal.mp3", cache)
    _export_mp3(eb["notes"], eb["cc64"], FULL_CLIP_SEC, 0.18, AUDIO_DIR / "satie_impressionist_v4_barline_pedal.mp3", cache)
    DATA_CACHE.write_text(json.dumps({"raw": raw_entry, "learned": el, "barline": eb}), encoding="utf-8")
    print("Exported all 3 MP3 previews and cached data in", DATA_CACHE)


def _ribbon(draw: ImageDraw.ImageDraw, y0: int = 0, band_h: int = 3) -> None:
    for i, col in enumerate(MISTRAL_BANDS):
        draw.rectangle([0, y0 + i * band_h, W, y0 + (i + 1) * band_h], fill=col)


def _footer(draw: ImageDraw.ImageDraw, right_text: str = "") -> None:
    draw.line([(36, H - 38), (W - 36, H - 38)], fill=BORDER, width=1)
    draw.text((36, H - 28), f"{GITHUB_TIMESTRAL}   |   {GITHUB_SHEET2MIDI}", font=F_SMALL, fill=TEXT_MUTED)
    if right_text:
        bb = draw.textbbox((0, 0), right_text, font=F_SMALL)
        draw.text((W - 36 - (bb[2] - bb[0]), H - 28), right_text, font=F_SMALL, fill=TEXT_MUTED)


def _load_logo(max_h: int) -> Image.Image | None:
    if not LOGO_PATH.is_file():
        return None
    img = Image.open(LOGO_PATH).convert("RGBA")
    return img.resize((max(1, int(img.width * (max_h / max(1, img.height)))), max_h), Image.Resampling.LANCZOS)


def _cc64_at(cc64: list[list[float]], t: float) -> float:
    val = 0.0
    for tc, v in cc64:
        if tc <= t:
            val = float(v)
        else:
            break
    return val


def _draw_panel(
    im: Image.Image,
    draw: ImageDraw.ImageDraw,
    x0: int,
    x1: int,
    title: str,
    subtitle: str,
    entry: dict[str, Any],
    accent: tuple[int, int, int],
    is_active: bool,
    play_t: float,
    clip_sec: float,
) -> None:
    pw = x1 - x0
    dim_alpha = 1.0 if is_active else 0.42
    border_col = accent if is_active else BORDER
    border_w = 2 if is_active else 1

    # Outer panel frame
    draw.rounded_rectangle([x0, 96, x1, 668], radius=12, fill=CARD, outline=border_col, width=border_w)
    # Header bar
    head_bg = tuple(int(c * 0.22 + 22 * 0.78) for c in accent) if is_active else CARD_ALT
    draw.rounded_rectangle([x0 + 2, 98, x1 - 2, 152], radius=10, fill=head_bg)
    status_lbl = "NOW PLAYING" if is_active else "STANDBY"
    status_col = accent if is_active else TEXT_MUTED
    bb_s = draw.textbbox((0, 0), status_lbl, font=F_TINY_B)
    sw = bb_s[2] - bb_s[0] + 18
    draw.rounded_rectangle([x1 - 14 - sw, 113, x1 - 14, 137], radius=12, fill=BG, outline=status_col, width=1)
    draw.text((x1 - 14 - sw + 9, 119), status_lbl, font=F_TINY_B, fill=status_col)
    draw.text((x0 + 16, 106), title, font=F_H2, fill=TEXT_FG if is_active else TEXT_MUTED)
    draw.text((x0 + 16, 131), subtitle, font=F_SMALL, fill=TEXT_MUTED)

    # Compact metric strip
    metrics = [
        ("VEL", f"{entry['vel_min']} to {entry['vel_max']}"),
        ("VOICING", f"{entry['voicing_gap']:+.2f}"),
        ("TEMPO", f"{entry['bpm_min']:.1f} to {entry['bpm_max']:.1f}"),
        ("PEDAL", f"{entry['cc64_count']} ev" if entry["cc64_count"] else "Off"),
    ]
    mw = (pw - 28 - 8 * 3) // 4
    for i, (k, v) in enumerate(metrics):
        mx = x0 + 14 + i * (mw + 8)
        draw.rounded_rectangle([mx, 162, mx + mw, 204], radius=7, fill=CARD_ALT, outline=BORDER, width=1)
        draw.text((mx + 8, 168), k, font=F_TINY_B, fill=TEXT_MUTED)
        draw.text((mx + 8, 184), v, font=F_SMALL_B, fill=accent if is_active else TEXT_MUTED)

    notes = [n for n in entry["notes"] if n[0] <= clip_sec]
    pitches = [n[2] for n in notes]
    p_lo = (min(pitches) - 3) if pitches else 45
    p_hi = (max(pitches) + 3) if pitches else 84
    p_span = max(12, p_hi - p_lo)

    # Piano roll lane
    rx0, ry0, rx1, ry1 = x0 + 14, 214, x1 - 14, 428
    draw.rounded_rectangle([rx0, ry0, rx1, ry1], radius=8, fill=BG, outline=BORDER, width=1)
    for g in range(1, 6):
        gx = rx0 + int((rx1 - rx0) * g / 6)
        draw.line([(gx, ry0 + 1), (gx, ry1 - 1)], fill=GRID_LINE, width=1)
    nh = max(4, min(11, int((ry1 - ry0 - 20) / p_span)))
    for n in notes:
        t0, t1, pitch, vel = float(n[0]), min(clip_sec, float(n[1])), int(n[2]), int(n[3])
        nx0 = rx0 + 6 + int((t0 / clip_sec) * (rx1 - rx0 - 12))
        nx1 = max(nx0 + 3, rx0 + 6 + int((t1 / clip_sec) * (rx1 - rx0 - 12)))
        cy = ry1 - 10 - int(((pitch - p_lo) / p_span) * (ry1 - ry0 - 20))
        bright = (0.30 + 0.70 * max(0.0, min(1.0, (vel - 18) / 72.0))) * dim_alpha
        col = tuple(int(c * bright + 24 * (1 - bright)) for c in accent)
        draw.rounded_rectangle([nx0, cy - nh // 2, nx1, cy + nh // 2], radius=2, fill=col)
        if is_active and t0 <= play_t <= t1:
            draw.rounded_rectangle([nx0 - 1, cy - nh // 2 - 1, nx1 + 1, cy + nh // 2 + 1], radius=2, fill=TEXT_FG, outline=accent, width=1)

    # Velocity bars lane
    vy0, vy1 = 440, 520
    draw.rounded_rectangle([rx0, vy0, rx1, vy1], radius=8, fill=BG, outline=BORDER, width=1)
    draw.text((rx0 + 10, vy0 + 5), "VELOCITY", font=F_TINY_B, fill=TEXT_MUTED)
    for n in notes:
        t0, vel = float(n[0]), int(n[3])
        px = rx0 + 8 + int((t0 / clip_sec) * (rx1 - rx0 - 16))
        frac = max(0.06, min(1.0, (vel - 15) / 80.0))
        py = vy1 - 8 - int(frac * (vy1 - vy0 - 26))
        passed = is_active and t0 <= play_t
        col = accent if passed else tuple(int(c * 0.35 + 24 * 0.65) for c in accent)
        draw.line([(px, vy1 - 8), (px, py)], fill=col, width=3)

    # Agogic note delay curve lane
    dy0, dy1 = 532, 594
    draw.rounded_rectangle([rx0, dy0, rx1, dy1], radius=8, fill=BG, outline=BORDER, width=1)
    draw.text((rx0 + 10, dy0 + 5), "AGOGIC TIMING SHIFT", font=F_TINY_B, fill=TEXT_MUTED)
    base_y = dy1 - 8
    max_d = max(120.0, max((abs(float(n[4])) for n in notes if len(n) > 4), default=0.0) * 1.12)
    pts_d = []
    for n in notes:
        t0 = float(n[0])
        dms = float(n[4]) if len(n) > 4 else 0.0
        px = rx0 + 8 + int((t0 / clip_sec) * (rx1 - rx0 - 16))
        val = max(0.0, min(1.0, abs(dms) / max_d))
        py = base_y - int(val * (dy1 - dy0 - 30))
        if not pts_d or px > pts_d[-1][0]:
            pts_d.append((px, py))
    if len(pts_d) >= 2:
        draw.line(pts_d, fill=tuple(int(c * 0.45 * dim_alpha + 24 * (1 - 0.45 * dim_alpha)) for c in TEAL), width=2)
    if is_active:
        act_d = [p for p in pts_d if p[0] <= rx0 + 8 + int((play_t / clip_sec) * (rx1 - rx0 - 16))]
        if len(act_d) >= 2:
            draw.line(act_d, fill=TEAL, width=3)

    # CC64 pedal lane
    py0, py1 = 606, 656
    draw.rounded_rectangle([rx0, py0, rx1, py1], radius=8, fill=BG, outline=BORDER, width=1)
    draw.text((rx0 + 10, py0 + 5), "CC64 PEDAL", font=F_TINY_B, fill=TEXT_MUTED)
    if entry["cc64"]:
        n_px = rx1 - rx0 - 16
        pts_p = []
        for i in range(0, n_px + 1, 3):
            tt = (i / max(1, n_px)) * clip_sec
            cv = _cc64_at(entry["cc64"], tt) / 127.0
            pts_p.append((rx0 + 8 + i, py1 - 6 - int(cv * (py1 - py0 - 22))))
        if len(pts_p) >= 2:
            draw.line(pts_p, fill=accent if is_active else tuple(int(c * 0.35 + 24 * 0.65) for c in accent), width=2)
        if is_active:
            cur_cc = int(round(_cc64_at(entry["cc64"], play_t)))
            draw.text((rx1 - 74, py0 + 5), f"{cur_cc:3d}/127", font=F_TINY_B, fill=accent)
    else:
        draw.line([(rx0 + 8, py1 - 8), (rx1 - 8, py1 - 8)], fill=GRID_LINE, width=2)
        draw.text((rx1 - 46, py0 + 5), "OFF", font=F_TINY_B, fill=TEXT_MUTED)

    if is_active:
        px = rx0 + 6 + int((play_t / clip_sec) * (rx1 - rx0 - 12))
        draw.line([(px, ry0 + 2), (px, py1 - 2)], fill=TEXT_FG, width=2)


def _render_frame(raw: dict[str, Any], imp: dict[str, Any], logo_sm: Image.Image | None, active_side: str, play_t: float) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    _ribbon(draw, 0, 3)
    if logo_sm is not None:
        im.paste(logo_sm, (36, 20), logo_sm)
    tx = (36 + logo_sm.width + 16) if logo_sm is not None else 36
    draw.text((tx, 22), "Satie Gymnopedie No. 1: Side by Side Comparison", font=F_H1, fill=TEXT_FG)
    draw.text((tx, 52), "Bars 1 to 12  |  Shared Yamaha C5 Salamander synth and concert hall reverb  |  0.00 ms chord spread", font=F_SMALL, fill=TEXT_MUTED)

    _draw_panel(
        im, draw, 36, 626,
        "1. Original Raw MIDI",
        "Flat velocity 64, fixed 74 BPM, no pedal",
        raw, STONE, active_side == "left", play_t, VIDEO_CLIP_SEC,
    )
    _draw_panel(
        im, draw, 654, W - 36,
        "2. Timestral 5M V4 Impressionist",
        "Learned touch, watercolor voicing, agogic float",
        imp, GOLD, active_side == "right", play_t, VIDEO_CLIP_SEC,
    )
    _footer(draw, "Left plays first, then right on the exact same score")
    return im


def _intro_frame(logo: Image.Image | None) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    _ribbon(draw, 0, 4)
    if logo is not None:
        im.paste(logo, ((W - logo.width) // 2, 108), logo)
    t = "Satie Gymnopedie No. 1"
    bb = draw.textbbox((0, 0), t, font=F_TITLE)
    draw.text(((W - (bb[2] - bb[0])) // 2, 366), t, font=F_TITLE, fill=TEXT_FG)
    s = "Original Raw Score MIDI   vs   Timestral 5M V4 Impressionist"
    bb2 = draw.textbbox((0, 0), s, font=F_H2)
    draw.text(((W - (bb2[2] - bb2[0])) // 2, 426), s, font=F_H2, fill=GOLD)
    s2 = "True side by side split screen  |  Identical piano synth and hall reverb"
    bb3 = draw.textbbox((0, 0), s2, font=F_BODY)
    draw.text(((W - (bb3[2] - bb3[0])) // 2, 468), s2, font=F_BODY, fill=TEXT_MUTED)
    _footer(draw, "0.00 ms chord spread")
    return im


def _trans_frame(title: str, subtitle: str) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    _ribbon(draw, 0, 4)
    bb = draw.textbbox((0, 0), title, font=F_TITLE)
    draw.text(((W - (bb[2] - bb[0])) // 2, 300), title, font=F_TITLE, fill=GOLD)
    bb2 = draw.textbbox((0, 0), subtitle, font=F_H2)
    draw.text(((W - (bb2[2] - bb2[0])) // 2, 362), subtitle, font=F_H2, fill=TEXT_MUTED)
    _footer(draw)
    return im


def _outro_frame(raw: dict[str, Any], imp: dict[str, Any], logo: Image.Image | None) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    _ribbon(draw, 0, 4)
    if logo is not None:
        sm = logo.resize((max(1, int(logo.width * 0.62)), max(1, int(logo.height * 0.62))), Image.Resampling.LANCZOS)
        im.paste(sm, ((W - sm.width) // 2, 58), sm)
    head = "Side by Side Summary (83 Exact Notes)"
    bb = draw.textbbox((0, 0), head, font=F_TITLE)
    draw.text(((W - (bb[2] - bb[0])) // 2, 224), head, font=F_TITLE, fill=TEXT_FG)

    rows = [
        ("Velocity Range", f"{raw['vel_min']} to {raw['vel_max']} (flat, 1 value)", f"{imp['vel_min']} to {imp['vel_max']} ({imp['uniq_vel']} unique)"),
        ("Melody vs Accompaniment", f"{raw['voicing_gap']:+.2f} (flat)", f"{imp['voicing_gap']:+.2f} (watercolor blend)"),
        ("Tempo Breathing", "74.0 BPM fixed", f"{imp['bpm_min']:.1f} to {imp['bpm_max']:.1f} BPM"),
        ("Sustain Pedal (CC64)", "Off (0 events)", f"{imp['cc64_count']} events (mean {imp['cc64_mean']:.0f}/127)"),
    ]
    y = 304
    for lbl, lval, rval in rows:
        draw.rounded_rectangle([140, y, W - 140, y + 60], radius=10, fill=CARD, outline=BORDER, width=1)
        draw.text((168, y + 20), lbl, font=F_BODY, fill=TEXT_MUTED)
        draw.text((520, y + 20), lval, font=F_MONO, fill=STONE)
        draw.text((820, y + 20), rval, font=F_MONO, fill=GOLD)
        y += 72
    _footer(draw, "Mistral Timestral 5M V4 Impressionist")
    return im


def stage_render_video(pedal_mode: str) -> None:
    d = json.loads(DATA_CACHE.read_text(encoding="utf-8"))
    raw = d["raw"]
    imp = d[pedal_mode]

    # Promote the chosen Impressionist preview to the canonical filename
    chosen_src = AUDIO_DIR / f"satie_impressionist_v4_{pedal_mode}_pedal.mp3"
    canon_mp3 = AUDIO_DIR / "satie_impressionist_v4.mp3"
    canon_mp3.write_bytes(chosen_src.read_bytes())

    logo = _load_logo(220)
    logo_sm = _load_logo(46)

    intro_s, trans_s, outro_s = 2.4, 1.0, 3.8
    cache: dict[str, np.ndarray] = {}
    aud_raw = apply_master_limiter(
        match_active_rms(render_piano_audio(raw["notes"], raw["cc64"], SALAMANDER_DIR, VIDEO_CLIP_SEC, sr=SR, reverb_wet=0.16, reverb_dry=0.96, tail_fade_s=0.65, sample_cache=cache), 0.095),
        0.88,
    )
    aud_imp = apply_master_limiter(
        match_active_rms(render_piano_audio(imp["notes"], imp["cc64"], SALAMANDER_DIR, VIDEO_CLIP_SEC, sr=SR, reverb_wet=0.18, reverb_dry=0.96, tail_fade_s=0.65, sample_cache=cache), 0.095),
        0.88,
    )
    full_audio = np.concatenate([
        np.zeros((int(round(intro_s * SR)), 2), dtype=np.float32),
        aud_raw,
        np.zeros((int(round(trans_s * SR)), 2), dtype=np.float32),
        aud_imp,
        np.zeros((int(round(outro_s * SR)), 2), dtype=np.float32),
    ], axis=0)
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
    total_f = 0

    fb = _intro_frame(logo).tobytes()
    for _ in range(int(round(intro_s * FPS))):
        proc.stdin.write(fb)
        total_f += 1

    nf = int(round(VIDEO_CLIP_SEC * FPS))
    for fi in range(nf):
        proc.stdin.write(_render_frame(raw, imp, logo_sm, "left", min(VIDEO_CLIP_SEC, fi / FPS)).tobytes())
        total_f += 1
    print(f"Rendered Pass 1 left (Original Raw MIDI, {nf} frames)")

    tb = _trans_frame("Now: Timestral 5M V4 Impressionist", "Watch velocity, agogic timing shift, and CC64 pedal come alive").tobytes()
    for _ in range(int(round(trans_s * FPS))):
        proc.stdin.write(tb)
        total_f += 1

    for fi in range(nf):
        t = min(VIDEO_CLIP_SEC, fi / FPS)
        fr = _render_frame(raw, imp, logo_sm, "right", t)
        if fi == nf // 2:
            fr.save(PREVIEW_PNG)
        proc.stdin.write(fr.tobytes())
        total_f += 1
    print(f"Rendered Pass 2 right (Timestral 5M V4 Impressionist, {nf} frames)")

    ob = _outro_frame(raw, imp, logo).tobytes()
    for _ in range(int(round(outro_s * FPS))):
        proc.stdin.write(ob)
        total_f += 1

    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    print(f"Saved {MP4_PATH} ({MP4_PATH.stat().st_size / (1024*1024):.2f} MB, {total_f / FPS:.1f}s)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--export-audio", action="store_true")
    p.add_argument("--render-video", action="store_true")
    p.add_argument("--pedal-mode", choices=("learned", "barline"), default="learned")
    args = p.parse_args()
    if args.export_audio:
        stage_export_audio()
    if args.render_video:
        stage_render_video(args.pedal_mode)


if __name__ == "__main__":
    main()

"""Mistral styled split screen comparison for Schumann Traumerei (Op. 15 No. 7).

Left:  Honest full duration Original Raw Score MIDI (flat vel 64, fixed 64 BPM, no pedal)
Right: Timestral 5M V4 Yarden touch + VirtuosoNet continuous CC64 half pedal

Usage:
  PYTHONPATH="/Volumes/Crucial X9/Development/New Projects/sheet2midi/src" \
    /tmp/pedal_models_eval/venv_pt/bin/python scripts/render_traumerei_side_by_side_v4.py
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
from miditoolkit import MidiFile
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from piano_synth import apply_master_limiter, match_active_rms, render_piano_audio  # noqa: E402
from sheet2midi.ingest.musicxml import load_musicxml  # noqa: E402
from sheet2midi.midi.smf import parse_midi, verify_midi, write_midi  # noqa: E402
from sheet2midi.realize.ornaments import expand_graces  # noqa: E402
from sheet2midi.realize.performance import (  # noqa: E402
    RealizedNote,
    RealizedPerformance,
    RealizedTrack,
)
from sheet2midi.realize.timeline import build_play_notes, unroll_part_measures  # noqa: E402

REPO_DIR = Path(__file__).resolve().parents[1]
XML_PATH = REPO_DIR / "examples" / "schumann_traumerei.musicxml"
VN_HYBRID_SRC = Path("/tmp/pedal_models_eval/midi/traumerei_timestral_v4_plus_vn_pedal.mid")
LOGO_PATH = REPO_DIR / "docs" / "assets" / "logo.png"

MIDI_DIR = REPO_DIR / "demo" / "midi"
AUDIO_DIR = REPO_DIR / "demo" / "audio"
VIDEO_DIR = REPO_DIR / "demo" / "video"

RAW_MIDI_OUT = MIDI_DIR / "traumerei_original_raw.mid"
HYBRID_MIDI_OUT = MIDI_DIR / "traumerei_timestral_v4_vn_pedal.mid"
RAW_MP3_OUT = AUDIO_DIR / "traumerei_original_raw.mp3"
HYBRID_MP3_OUT = AUDIO_DIR / "traumerei_timestral_v4_vn_pedal.mp3"
MP4_OUT = VIDEO_DIR / "traumerei_original_vs_timestral_v4.mp4"

WAV_TMP = Path("/tmp/traumerei_sbs_v4_audio.wav")
INTRO_PNG = Path("/tmp/traumerei_sbs_intro.png")
PREVIEW_PNG = Path("/tmp/traumerei_sbs_preview.png")
OUTRO_PNG = Path("/tmp/traumerei_sbs_outro.png")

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
FULL_PREVIEW_SEC = 45.0

# Exact bar 9 F major home cadence cutoffs (right before next phrase E4 pickup)
CLIP_RAW_SEC = 33.15
CLIP_V4_SEC = 34.70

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
F_H2 = _load_font(18, bold=True)
F_BODY = _load_font(16, bold=False)
F_SMALL = _load_font(13, bold=False)
F_SMALL_B = _load_font(13, bold=True)
F_TINY_B = _load_font(11, bold=True)
F_MONO = _load_font(14, bold=True)


def _build_honest_raw_traumerei() -> tuple[RealizedPerformance, list[list[Any]]]:
    """Build honest full duration flat raw score MIDI directly from MusicXML."""
    score = load_musicxml(str(XML_PATH))
    part = score.parts[0]
    unr = unroll_part_measures(part.measures)
    pns, _ = build_play_notes(part, unr)

    notes_raw: list[tuple[float, float, int, int]] = []
    for pn in pns:
        g_evs, m_on, m_dur = expand_graces(
            pn.onset,
            pn.duration,
            pn.graces,
            principal_midi=pn.pitch.midi,
            pre_beat_acciaccatura=True,
        )
        for g_midi, g_on, g_dur, _ in g_evs:
            notes_raw.append((float(g_on), float(g_on + g_dur), int(g_midi), 64))
        notes_raw.append((float(m_on), float(m_on + m_dur), int(pn.pitch.midi), 64))
    notes_raw.sort(key=lambda x: (x[0], x[2], -(x[1] - x[0])))

    # Deduplicate simultaneous same pitch collisions keeping longest sustain
    dedup: list[tuple[float, float, int, int]] = []
    for s, e, p, v in notes_raw:
        found = False
        for i in range(len(dedup) - 1, -1, -1):
            ds, de, dp, dv = dedup[i]
            if s - ds > 0.025:
                break
            if dp == p:
                dedup[i] = (ds, max(de, e), dp, dv)
                found = True
                break
        if not found:
            dedup.append((s, e, p, v))

    # Trim overlapping same pitch releases cleanly before the next attack
    by_p: dict[int, list[list[Any]]] = {}
    for s, e, p, v in dedup:
        by_p.setdefault(p, []).append([s, e, p, v])
    clean: list[tuple[float, float, int, int]] = []
    for lst in by_p.values():
        lst.sort(key=lambda x: x[0])
        for i in range(len(lst) - 1):
            if lst[i][1] > lst[i + 1][0]:
                lst[i][1] = max(lst[i][0] + 0.02, lst[i + 1][0])
        clean.extend((x[0], x[1], x[2], x[3]) for x in lst)
    clean.sort(key=lambda x: (x[0], x[2]))

    bpm = 64.0
    spq = 60.0 / bpm
    rnotes = [
        RealizedNote(
            tick_on=int(round(s * PPQ)),
            tick_off=max(int(round(s * PPQ)) + 12, int(round(e * PPQ))),
            channel=0,
            pitch=p,
            velocity=64,
        )
        for s, e, p, _ in clean
    ]
    max_tick = max(n.tick_off for n in rnotes)
    dur_s = (max_tick / PPQ) * spq
    perf = RealizedPerformance(
        title="Schumann Traumerei (Original Raw Score MIDI)",
        ppq=PPQ,
        total_ticks=max_tick,
        duration_seconds=dur_s,
        tempo_events=[(0, bpm)],
        time_sigs=[(0, 4, 4)],
        key_sigs=[(0, -1, 0)],
        markers=[],
        tracks=[RealizedTrack(name=part.name, channel=0, program=0, profile_name="piano", notes=rnotes, ccs=[], lyrics=[])],
    )
    notes_sec = [[round(s * spq, 4), round(e * spq, 4), int(p), 64, 0.0] for s, e, p, _ in clean]
    return perf, notes_sec


def _load_midi_entry(path: Path, raw_ref_notes: list[list[Any]] | None, clip_sec: float) -> dict[str, Any]:
    mid = MidiFile(str(path))
    tmap = mid.get_tick_to_time_mapping()
    raw_ns: list[tuple[float, float, int, int]] = []
    cc64_all: list[list[float]] = []
    for inst in mid.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            raw_ns.append((float(tmap[n.start]), float(tmap[n.end]), int(n.pitch), int(n.velocity)))
        for c in inst.control_changes:
            if c.number == 64:
                cc64_all.append([round(float(tmap[c.time]), 4), int(c.value)])
    raw_ns.sort(key=lambda x: (x[0], x[2]))
    cc64_all.sort(key=lambda x: x[0])

    # Compute exact timing shift against raw score onset (1 to 1 when counts match)
    notes_with_shift: list[list[Any]] = []
    if raw_ref_notes is not None and len(raw_ns) == len(raw_ref_notes):
        for i, (s, e, p, v) in enumerate(raw_ns):
            d_ms = (s - float(raw_ref_notes[i][0])) * 1000.0
            notes_with_shift.append([round(s, 4), round(e, 4), p, v, round(d_ms, 2)])
    else:
        for s, e, p, v in raw_ns:
            notes_with_shift.append([round(s, 4), round(e, 4), p, v, 0.0])

    clip_notes = [n for n in notes_with_shift if n[0] < clip_sec]
    clip_cc64 = [c for c in cc64_all if c[0] < clip_sec]
    clip_bpms = [float(t.tempo) for t in mid.tempo_changes if float(tmap[t.time]) < clip_sec]
    if not clip_bpms:
        clip_bpms = [64.0]

    # Measure chord spread across simultaneous onset groups inside clip
    groups: list[list[list[Any]]] = []
    for n in clip_notes:
        if groups and abs(n[0] - groups[-1][0][0]) < 0.04:
            groups[-1].append(n)
        else:
            groups.append([n])
    mels: list[int] = []
    accs: list[int] = []
    spreads: list[float] = []
    for g in groups:
        if len(g) >= 2:
            sg = sorted(g, key=lambda x: x[2])
            mels.append(sg[-1][3])
            accs.extend(x[3] for x in sg[:-1])
            ts = [x[0] for x in g]
            spreads.append((max(ts) - min(ts)) * 1000.0)
    v_gap = round(float(np.mean(mels) - np.mean(accs)), 2) if (mels and accs) else 0.0
    vels = [n[3] for n in clip_notes]

    # Full piece CC64 duty & acoustic pause stats
    full_dur = max(n[1] for n in raw_ns)
    ped_down_s = 0.0
    if cc64_all:
        ct, cv = 0.0, 0
        for tc, val in cc64_all:
            if cv >= 32:
                ped_down_s += max(0.0, tc - ct)
            ct, cv = tc, val
        if cv >= 32:
            ped_down_s += max(0.0, full_dur - ct)
    duty_pct = round(100.0 * ped_down_s / max(full_dur, 1e-6), 1)

    # Acoustic phrase breath count (clip)
    def ped_end(t_off: float) -> float:
        val = 0
        idx = -1
        for k, (tc, cv) in enumerate(cc64_all):
            if tc <= t_off + 1e-6:
                val, idx = cv, k
            else:
                break
        if val < 32:
            return t_off
        for tc, cv in cc64_all[idx + 1:]:
            if cv < 32:
                return tc
        return full_dur

    pints = sorted([(n[0], ped_end(n[1])) for n in raw_ns])
    pm: list[tuple[float, float]] = []
    for s, e in pints:
        if pm and s <= pm[-1][1] + 1e-4:
            pm[-1] = (pm[-1][0], max(pm[-1][1], e))
        else:
            pm.append((s, e))
    pgaps = [(pm[i + 1][0] - pm[i][1]) * 1000.0 for i in range(len(pm) - 1)]

    return {
        "notes_all": notes_with_shift,
        "cc64_all": cc64_all,
        "notes": clip_notes,
        "cc64": clip_cc64,
        "clip_sec": clip_sec,
        "total_notes_all": len(notes_with_shift),
        "total_notes_clip": len(clip_notes),
        "vel_min": min(vels),
        "vel_max": max(vels),
        "uniq_vel": len(set(vels)),
        "vel_std": round(float(np.std(vels)), 2),
        "voicing_gap": v_gap,
        "bpm_min": round(min(clip_bpms), 1),
        "bpm_max": round(max(clip_bpms), 1),
        "cc64_count_clip": len(clip_cc64),
        "cc64_count_all": len(cc64_all),
        "cc64_mean_clip": round(float(np.mean([c[1] for c in clip_cc64])), 1) if clip_cc64 else 0.0,
        "cc64_duty_pct": duty_pct,
        "uniq_cc64_all": len({int(c[1]) for c in cc64_all}),
        "chord_spread_mean_ms": round(float(np.mean(spreads)), 2) if spreads else 0.0,
        "max_pause_ms": round(max(pgaps), 0) if pgaps else 0.0,
        "pauses_gt50": sum(1 for g in pgaps if g > 50.0),
    }


def _save_mp3(buf: np.ndarray, dest: Path) -> None:
    pcm = (np.clip(buf, -0.99, 0.99) * 32767.0).astype("<i2").tobytes()
    subprocess.run(
        [
            "/opt/homebrew/bin/ffmpeg", "-y", "-v", "error",
            "-f", "s16le", "-ar", str(SR), "-ac", "2", "-i", "pipe:0",
            "-codec:a", "libmp3lame", "-b:a", "192k", str(dest),
        ],
        input=pcm,
        check=True,
    )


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
    draw: ImageDraw.ImageDraw,
    x0: int,
    x1: int,
    title: str,
    subtitle: str,
    entry: dict[str, Any],
    accent: tuple[int, int, int],
    is_active: bool,
    play_t: float,
) -> None:
    clip_sec = float(entry["clip_sec"])
    pw = x1 - x0
    dim_alpha = 1.0 if is_active else 0.44
    border_col = accent if is_active else BORDER
    border_w = 2 if is_active else 1

    draw.rounded_rectangle([x0, 96, x1, 668], radius=12, fill=CARD, outline=border_col, width=border_w)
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

    metrics = [
        ("VEL", f"{entry['vel_min']} to {entry['vel_max']}"),
        ("VOICING", f"{entry['voicing_gap']:+.2f}"),
        ("TEMPO", f"{entry['bpm_min']:.1f} to {entry['bpm_max']:.1f}"),
        ("PEDAL", f"{entry['cc64_count_clip']} ev" if entry["cc64_count_clip"] else "Off"),
    ]
    mw = (pw - 28 - 8 * 3) // 4
    for i, (k, v) in enumerate(metrics):
        mx = x0 + 14 + i * (mw + 8)
        draw.rounded_rectangle([mx, 162, mx + mw, 204], radius=7, fill=CARD_ALT, outline=BORDER, width=1)
        draw.text((mx + 8, 168), k, font=F_TINY_B, fill=TEXT_MUTED)
        draw.text((mx + 8, 184), v, font=F_SMALL_B, fill=accent if is_active else TEXT_MUTED)

    notes = entry["notes"]
    pitches = [n[2] for n in notes]
    p_lo = (min(pitches) - 3) if pitches else 40
    p_hi = (max(pitches) + 3) if pitches else 80
    p_span = max(12, p_hi - p_lo)

    # Piano roll lane
    rx0, ry0, rx1, ry1 = x0 + 14, 214, x1 - 14, 428
    draw.rounded_rectangle([rx0, ry0, rx1, ry1], radius=8, fill=BG, outline=BORDER, width=1)
    for g in range(1, 8):
        gx = rx0 + int((rx1 - rx0) * g / 8)
        draw.line([(gx, ry0 + 1), (gx, ry1 - 1)], fill=GRID_LINE, width=1)
    nh = max(4, min(9, int((ry1 - ry0 - 20) / p_span)))
    for n in notes:
        t0, t1, pitch, vel = float(n[0]), min(clip_sec, float(n[1])), int(n[2]), int(n[3])
        nx0 = rx0 + 6 + int((t0 / clip_sec) * (rx1 - rx0 - 12))
        nx1 = max(nx0 + 3, rx0 + 6 + int((t1 / clip_sec) * (rx1 - rx0 - 12)))
        cy = ry1 - 10 - int(((pitch - p_lo) / p_span) * (ry1 - ry0 - 20))
        bright = (0.30 + 0.70 * max(0.0, min(1.0, (vel - 20) / 70.0))) * dim_alpha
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
        frac = max(0.06, min(1.0, (vel - 18) / 78.0))
        py = vy1 - 8 - int(frac * (vy1 - vy0 - 26))
        passed = is_active and t0 <= play_t
        col = accent if passed else tuple(int(c * 0.35 + 24 * 0.65) for c in accent)
        draw.line([(px, vy1 - 8), (px, py)], fill=col, width=2)

    # Agogic timing shift lane (auto scaled with generous headroom below label)
    dy0, dy1 = 532, 594
    draw.rounded_rectangle([rx0, dy0, rx1, dy1], radius=8, fill=BG, outline=BORDER, width=1)
    draw.text((rx0 + 10, dy0 + 5), "AGOGIC TIMING SHIFT", font=F_TINY_B, fill=TEXT_MUTED)
    base_y = dy1 - 8
    max_d = max(140.0, max((abs(float(n[4])) for n in notes), default=0.0) * 1.15)
    pts_d: list[tuple[int, int]] = []
    for n in notes:
        t0 = float(n[0])
        dms = abs(float(n[4]))
        px = rx0 + 8 + int((t0 / clip_sec) * (rx1 - rx0 - 16))
        val = max(0.0, min(1.0, dms / max_d))
        py = base_y - int(val * (dy1 - dy0 - 30))
        if not pts_d or px > pts_d[-1][0]:
            pts_d.append((px, py))
    if len(pts_d) >= 2:
        draw.line(pts_d, fill=tuple(int(c * 0.45 * dim_alpha + 24 * (1 - 0.45 * dim_alpha)) for c in TEAL), width=2)
    if is_active:
        cutoff_x = rx0 + 8 + int((play_t / clip_sec) * (rx1 - rx0 - 16))
        act_d = [p for p in pts_d if p[0] <= cutoff_x]
        if len(act_d) >= 2:
            draw.line(act_d, fill=TEAL, width=3)

    # Continuous CC64 sustain pedal waveform lane
    py0, py1 = 606, 656
    draw.rounded_rectangle([rx0, py0, rx1, py1], radius=8, fill=BG, outline=BORDER, width=1)
    draw.text((rx0 + 10, py0 + 5), "CC64 PEDAL", font=F_TINY_B, fill=TEXT_MUTED)
    if entry["cc64"]:
        n_px = rx1 - rx0 - 16
        pts_p: list[tuple[int, int]] = []
        for i in range(0, n_px + 1, 2):
            tt = (i / max(1, n_px)) * clip_sec
            cv = _cc64_at(entry["cc64"], tt) / 127.0
            pts_p.append((rx0 + 8 + i, py1 - 6 - int(cv * (py1 - py0 - 24))))
        if len(pts_p) >= 2:
            draw.line(pts_p, fill=accent if is_active else tuple(int(c * 0.35 + 24 * 0.65) for c in accent), width=2)
        if is_active:
            cur_cc = int(round(_cc64_at(entry["cc64"], play_t)))
            draw.text((rx1 - 64, py0 + 5), f"{cur_cc:3d}/127", font=F_TINY_B, fill=accent)
    else:
        draw.line([(rx0 + 8, py1 - 8), (rx1 - 8, py1 - 8)], fill=GRID_LINE, width=2)
        draw.text((rx1 - 38, py0 + 5), "OFF", font=F_TINY_B, fill=TEXT_MUTED)

    if is_active:
        px = rx0 + 6 + int((play_t / clip_sec) * (rx1 - rx0 - 12))
        draw.line([(px, ry0 + 2), (px, py1 - 2)], fill=TEXT_FG, width=2)


def _render_frame(
    raw: dict[str, Any],
    hybrid: dict[str, Any],
    logo_sm: Image.Image | None,
    active_side: str,
    play_t: float,
) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    _ribbon(draw, 0, 3)
    if logo_sm is not None:
        im.paste(logo_sm, (36, 20), logo_sm)
    tx = (36 + logo_sm.width + 16) if logo_sm is not None else 36
    draw.text((tx, 22), "Schumann Traumerei (Op. 15 No. 7): Side by Side", font=F_H1, fill=TEXT_FG)
    draw.text(
        (tx, 52),
        "Pickup and bars 1 to 8  |  Shared Yamaha C5 Salamander synth and hall reverb  |  125 exact notes",
        font=F_SMALL,
        fill=TEXT_MUTED,
    )

    _draw_panel(
        draw, 36, 626,
        "1. Original Raw MIDI",
        "Flat velocity 64, fixed 64 BPM, no pedal",
        raw, STONE, active_side == "left", play_t,
    )
    _draw_panel(
        draw, 654, W - 36,
        "2. Timestral V4 + VirtuosoNet Pedal",
        "Yarden single pianist touch and continuous half pedal",
        hybrid, GOLD, active_side == "right", play_t,
    )
    _footer(draw, "Left plays first, then right on the exact same phrase")
    return im


def _intro_frame(logo: Image.Image | None) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    _ribbon(draw, 0, 4)
    if logo is not None:
        im.paste(logo, ((W - logo.width) // 2, 102), logo)
    t = "Schumann Traumerei (Op. 15 No. 7)"
    bb = draw.textbbox((0, 0), t, font=F_TITLE)
    draw.text(((W - (bb[2] - bb[0])) // 2, 358), t, font=F_TITLE, fill=TEXT_FG)
    s = "Original Raw Score MIDI   vs   Timestral 5M V4 + VirtuosoNet Pedal"
    bb2 = draw.textbbox((0, 0), s, font=F_H2)
    draw.text(((W - (bb2[2] - bb2[0])) // 2, 418), s, font=F_H2, fill=GOLD)
    s2 = "Unseen piece  |  Yarden single pianist touch and continuous half pedaling"
    bb3 = draw.textbbox((0, 0), s2, font=F_BODY)
    draw.text(((W - (bb3[2] - bb3[0])) // 2, 458), s2, font=F_BODY, fill=TEXT_MUTED)
    _footer(draw, "Shared Yamaha C5 Salamander synth and hall reverb")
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


def _outro_frame(raw: dict[str, Any], hybrid: dict[str, Any], logo: Image.Image | None) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(im)
    _ribbon(draw, 0, 4)
    if logo is not None:
        sm = logo.resize((max(1, int(logo.width * 0.62)), max(1, int(logo.height * 0.62))), Image.Resampling.LANCZOS)
        im.paste(sm, ((W - sm.width) // 2, 54), sm)
    head = "Side by Side Summary (Pickup and Bars 1 to 8)"
    bb = draw.textbbox((0, 0), head, font=F_TITLE)
    draw.text(((W - (bb[2] - bb[0])) // 2, 220), head, font=F_TITLE, fill=TEXT_FG)

    rows = [
        ("Velocity Range", f"{raw['vel_min']} to {raw['vel_max']} (flat, 1 value)", f"{hybrid['vel_min']} to {hybrid['vel_max']} ({hybrid['uniq_vel']} unique)"),
        ("Melody vs Accompaniment", f"{raw['voicing_gap']:+.2f} (flat)", f"{hybrid['voicing_gap']:+.2f} (singing top voice)"),
        ("Tempo Breathing", "64.0 BPM fixed", f"{hybrid['bpm_min']:.1f} to {hybrid['bpm_max']:.1f} BPM"),
        ("Continuous Pedal (CC64)", "Off (0 events)", f"{hybrid['cc64_count_clip']} events ({hybrid['uniq_cc64_all']} depths full)"),
        ("Chord Spread (Mean)", "0.00 ms", f"{hybrid['chord_spread_mean_ms']:.2f} ms"),
    ]
    y = 288
    for lbl, lval, rval in rows:
        draw.rounded_rectangle([120, y, W - 120, y + 54], radius=10, fill=CARD, outline=BORDER, width=1)
        draw.text((150, y + 18), lbl, font=F_BODY, fill=TEXT_MUTED)
        draw.text((480, y + 18), lval, font=F_MONO, fill=STONE)
        draw.text((790, y + 18), rval, font=F_MONO, fill=GOLD)
        y += 64
    _footer(draw, "Timestral 5M V4 Yarden + VirtuosoNet CC64")
    return im


def main() -> None:
    if not VN_HYBRID_SRC.is_file():
        raise FileNotFoundError(f"Missing hybrid MIDI: {VN_HYBRID_SRC}")

    MIDI_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Build honest full duration Original Raw Score MIDI
    raw_perf, raw_notes_sec = _build_honest_raw_traumerei()
    raw_bytes = write_midi(raw_perf, RAW_MIDI_OUT)
    errs = verify_midi(parse_midi(raw_bytes))
    assert not errs, f"Raw MIDI verification failed: {errs}"
    shutil.copy2(VN_HYBRID_SRC, HYBRID_MIDI_OUT)

    raw = _load_midi_entry(RAW_MIDI_OUT, None, CLIP_RAW_SEC)
    hybrid = _load_midi_entry(HYBRID_MIDI_OUT, raw_notes_sec, CLIP_V4_SEC)

    assert raw["total_notes_all"] == hybrid["total_notes_all"] == 461, (
        f"Note count mismatch: raw={raw['total_notes_all']} hybrid={hybrid['total_notes_all']}"
    )
    assert raw["total_notes_clip"] == hybrid["total_notes_clip"], (
        f"Clip note mismatch: raw={raw['total_notes_clip']} hybrid={hybrid['total_notes_clip']}"
    )
    print(f"raw    | clip={raw['total_notes_clip']} notes/{CLIP_RAW_SEC}s | vel={raw['vel_min']}..{raw['vel_max']} | gap={raw['voicing_gap']:+.2f} | bpm={raw['bpm_min']}..{raw['bpm_max']} | cc64=0")
    print(
        f"hybrid | clip={hybrid['total_notes_clip']} notes/{CLIP_V4_SEC}s | vel={hybrid['vel_min']}..{hybrid['vel_max']} (uniq={hybrid['uniq_vel']}) "
        f"| gap={hybrid['voicing_gap']:+.2f} | bpm={hybrid['bpm_min']}..{hybrid['bpm_max']} "
        f"| cc64={hybrid['cc64_count_clip']} (full={hybrid['cc64_count_all']}, {hybrid['uniq_cc64_all']} depths, duty={hybrid['cc64_duty_pct']}%) "
        f"| spread={hybrid['chord_spread_mean_ms']:.2f}ms | max_pause={hybrid['max_pause_ms']:.0f}ms"
    )

    # 2. Render 45s MP3 previews + exact cadence clip audio segments
    cache: dict[str, np.ndarray] = {}
    for entry, dest in ((raw, RAW_MP3_OUT), (hybrid, HYBRID_MP3_OUT)):
        n45 = [n for n in entry["notes_all"] if n[0] < FULL_PREVIEW_SEC - 0.5]
        c45 = [c for c in entry["cc64_all"] if c[0] < FULL_PREVIEW_SEC]
        buf45 = render_piano_audio(n45, c45, SALAMANDER_DIR, FULL_PREVIEW_SEC, sr=SR, reverb_wet=0.16, reverb_dry=0.96, tail_fade_s=0.9, sample_cache=cache)
        buf45 = apply_master_limiter(match_active_rms(buf45, target_rms=0.095), max_peak=0.88)
        _save_mp3(buf45, dest)
        print(f"Saved preview MP3: {dest.name} ({dest.stat().st_size // 1024} KB)")

    aud_raw = apply_master_limiter(
        match_active_rms(
            render_piano_audio(raw["notes"], raw["cc64"], SALAMANDER_DIR, CLIP_RAW_SEC, sr=SR, reverb_wet=0.16, reverb_dry=0.96, tail_fade_s=0.85, sample_cache=cache),
            target_rms=0.095,
        ),
        max_peak=0.88,
    )
    aud_hybrid = apply_master_limiter(
        match_active_rms(
            render_piano_audio(hybrid["notes"], hybrid["cc64"], SALAMANDER_DIR, CLIP_V4_SEC, sr=SR, reverb_wet=0.16, reverb_dry=0.96, tail_fade_s=0.85, sample_cache=cache),
            target_rms=0.095,
        ),
        max_peak=0.88,
    )

    intro_s, trans_s, outro_s = 2.4, 1.2, 4.0
    full_audio = np.concatenate([
        np.zeros((int(round(intro_s * SR)), 2), dtype=np.float32),
        aud_raw,
        np.zeros((int(round(trans_s * SR)), 2), dtype=np.float32),
        aud_hybrid,
        np.zeros((int(round(outro_s * SR)), 2), dtype=np.float32),
    ], axis=0)
    with wave.open(str(WAV_TMP), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((np.clip(full_audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())

    # 3. Render video frames directly into ffmpeg
    logo = _load_logo(220)
    logo_sm = _load_logo(46)
    proc = subprocess.Popen(
        [
            "/opt/homebrew/bin/ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "pipe:0",
            "-i", str(WAV_TMP),
            "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", str(SR),
            "-movflags", "+faststart", "-shortest", str(MP4_OUT),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    total_f = 0

    intro_img = _intro_frame(logo)
    intro_img.save(INTRO_PNG)
    fb = intro_img.tobytes()
    for _ in range(int(round(intro_s * FPS))):
        proc.stdin.write(fb)
        total_f += 1

    nf_raw = int(round(CLIP_RAW_SEC * FPS))
    for fi in range(nf_raw):
        proc.stdin.write(_render_frame(raw, hybrid, logo_sm, "left", min(CLIP_RAW_SEC, fi / FPS)).tobytes())
        total_f += 1
    print(f"Rendered Pass 1 left (Original Raw MIDI, {nf_raw} frames)")

    tb = _trans_frame("Now: Timestral V4 + VirtuosoNet Pedal", "Watch velocity, agogic timing shift, and continuous CC64 pedal come alive").tobytes()
    for _ in range(int(round(trans_s * FPS))):
        proc.stdin.write(tb)
        total_f += 1

    nf_hyb = int(round(CLIP_V4_SEC * FPS))
    for fi in range(nf_hyb):
        t = min(CLIP_V4_SEC, fi / FPS)
        fr = _render_frame(raw, hybrid, logo_sm, "right", t)
        if fi == nf_hyb // 2:
            fr.save(PREVIEW_PNG)
        proc.stdin.write(fr.tobytes())
        total_f += 1
    print(f"Rendered Pass 2 right (Timestral V4 + VirtuosoNet Pedal, {nf_hyb} frames)")

    outro_img = _outro_frame(raw, hybrid, logo)
    outro_img.save(OUTRO_PNG)
    ob = outro_img.tobytes()
    for _ in range(int(round(outro_s * FPS))):
        proc.stdin.write(ob)
        total_f += 1

    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    print(f"Saved {MP4_OUT} ({MP4_OUT.stat().st_size / (1024 * 1024):.2f} MB, {total_f / FPS:.1f}s)")


if __name__ == "__main__":
    main()

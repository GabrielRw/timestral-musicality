"""Reproducible 4 way comparison on unseen ASAP piano MIDI scores.

Compares Raw MIDI, Timestral V5.1 standalone pure NumPy forests (1.32 MB, zero PyTorch),
optional microbians/humanizer 1.0 (67.93 MB), and real ASAP concert pianist performances
rendered identically through scripts/piano_synth.py.

Usage:
    .venv/bin/python scripts/eval_unseen_midi_vs_humanizer.py \
        --asap-dir /tmp/asap_v5/raw \
        --humanizer-repo /tmp/humanizer_ab/repo \
        --humanizer-models /tmp/humanizer_ab/models \
        --humanizer-python /tmp/humanizer_ab/venv/bin/python \
        --out-dir /tmp/v51_unseen_midi
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import mido
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from compare_v5_vs_humanizer import (
    compute_metrics,
    fade_out_tail,
    parse_midi_seconds,
    render_clip,
    shift_to_zero,
    write_mp3,
)

from timestral_musicality.v5 import V5ForestBundle, humanize_midi_v5

REPO = Path(__file__).resolve().parents[1]
SR = 48000
CLIP_SEC = 35.0

PIECES: tuple[tuple[str, str, str, str, str, str, float, str], ...] = (
    (
        "chopin_berceuse",
        "Chopin/Berceuse_op_57/midi_score.mid",
        "Chopin/Berceuse_op_57/xml_score.musicxml",
        "Chopin/Berceuse_op_57/LeungM07M.mid",
        "Chopin",
        "romantic",
        54.4,
        "Chopin Berceuse Op. 57",
    ),
    (
        "ravel_pavane",
        "Ravel/Pavane/midi_score.mid",
        "Ravel/Pavane/xml_score.musicxml",
        "Ravel/Pavane/ChenS03.mid",
        "Ravel",
        "impressionist",
        49.5,
        "Ravel Pavane",
    ),
    (
        "rach_op23_4",
        "Rachmaninoff/Preludes_op_23/4/midi_score.mid",
        "Rachmaninoff/Preludes_op_23/4/xml_score.musicxml",
        "Rachmaninoff/Preludes_op_23/4/MorozovS09.mid",
        "Rachmaninoff",
        "romantic",
        60.0,
        "Rachmaninoff Prelude Op. 23 No. 4",
    ),
)


def _rescale_raw_tempo(src_mid: Path, dst_mid: Path, target_bpm: float) -> None:
    """Copy a raw quantized MIDI at the reference BPM with no sustain pedal."""
    mf = mido.MidiFile(str(src_mid))
    new_tempo = mido.bpm2tempo(target_bpm)
    out = mido.MidiFile(type=mf.type, ticks_per_beat=mf.ticks_per_beat)
    for tr in mf.tracks:
        nt = mido.MidiTrack()
        for msg in tr:
            if msg.type == "set_tempo":
                nt.append(msg.copy(tempo=new_tempo))
            elif msg.type == "control_change" and msg.control == 64:
                continue
            else:
                nt.append(msg.copy())
        out.tracks.append(nt)
    dst_mid.parent.mkdir(parents=True, exist_ok=True)
    out.save(str(dst_mid))


def _run_humanizer(
    hz_python: Path,
    hz_repo: Path,
    hz_models: Path,
    score_mid: Path,
    score_xml: Path,
    out_mid: Path,
    composer: str,
    bpm: float,
    tmp_dir: Path,
) -> tuple[float | None, str]:
    """Run microbians/humanizer 1.0 CLI, falling back to reexported MusicXML if needed."""
    script = hz_repo / "tools" / "humanize-piano.py"
    candidates: list[tuple[Path, str]] = [(score_mid, "midi_score.mid")]
    if score_xml.exists():
        candidates.append((score_xml, "xml_score.musicxml"))

    for cand, desc in candidates:
        t0 = time.perf_counter()
        res = subprocess.run(
            [
                str(hz_python),
                str(script),
                str(hz_models / "phrases.pt"),
                str(hz_models / "notes.pt"),
                str(cand),
                str(out_mid),
                "--composer",
                composer,
                "--bpm",
                str(bpm),
                "--take",
                "0",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        dt = time.perf_counter() - t0
        if res.returncode == 0 and out_mid.exists():
            return round(dt, 3), desc

    # Reexport MusicXML through sheet2midi if raw XML hits partitura grace chord quirks
    if score_xml.exists():
        from sheet2midi.ingest.musicxml import load_musicxml
        from sheet2midi.verify.audit_render import export_musicxml

        re_xml = tmp_dir / f"{out_mid.stem}_sheet2midi.musicxml"
        export_musicxml(load_musicxml(str(score_xml)), re_xml)
        t0 = time.perf_counter()
        res = subprocess.run(
            [
                str(hz_python),
                str(script),
                str(hz_models / "phrases.pt"),
                str(hz_models / "notes.pt"),
                str(re_xml),
                str(out_mid),
                "--composer",
                composer,
                "--bpm",
                str(bpm),
                "--take",
                "0",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        dt = time.perf_counter() - t0
        if res.returncode == 0 and out_mid.exists():
            return round(dt, 3), "sheet2midi reexported MusicXML"
    return None, "failed"


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate V5.1 standalone MIDI humanizer vs humanizer 1.0 and real pianists.")
    ap.add_argument("--asap-dir", type=Path, required=True, help="Root folder containing ASAP raw pieces")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for MP3 renders and JSON")
    ap.add_argument("--humanizer-repo", type=Path, default=None, help="Optional path to microbians/humanizer clone")
    ap.add_argument("--humanizer-models", type=Path, default=None, help="Optional path to humanizer-piano-1.0 weights")
    ap.add_argument("--humanizer-python", type=Path, default=Path(sys.executable), help="Python binary with humanizer deps")
    ap.add_argument("--skip-audio", action="store_true", help="Compute MIDI telemetry JSON without rendering MP3s")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = args.out_dir / "_tmp_mid"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    bundle = V5ForestBundle.load(REPO / "checkpoints" / "v5-forests")
    forest_mb = round(sum(p.stat().st_size for p in (REPO / "checkpoints" / "v5-forests").glob("*.npz")) / 1e6, 2)
    have_hz = bool(args.humanizer_repo and args.humanizer_models and args.humanizer_repo.exists() and args.humanizer_models.exists())
    hz_mb = 0.0
    if have_hz and args.humanizer_models is not None:
        hz_mb = round(sum(p.stat().st_size for p in args.humanizer_models.iterdir() if p.is_file() and p.suffix in (".pt", ".npz")) / 1e6, 2)

    cache: dict[str, np.ndarray] = {}
    results: dict[str, Any] = {
        "model_sizes_mb": {"timestral_v51_forests": forest_mb, "humanizer_v1_total": hz_mb},
        "pieces": {},
    }

    for key, rel_mid, rel_xml, rel_real, composer, genre, bpm, title in PIECES:
        raw_src = args.asap_dir / rel_mid
        xml_src = args.asap_dir / rel_xml
        real_src = args.asap_dir / rel_real
        if not raw_src.exists() or not real_src.exists():
            print(f"Skipping {title}: missing ASAP files under {args.asap_dir}")
            continue

        raw_mid = tmp_dir / f"{key}_raw.mid"
        v51_mid = tmp_dir / f"{key}_v51.mid"
        _rescale_raw_tempo(raw_src, raw_mid, bpm)

        t0 = time.perf_counter()
        v51_stats = humanize_midi_v5(raw_src, v51_mid, forest_bundle=bundle, composer=composer, genre=genre, bpm=bpm)
        infer_s = round(time.perf_counter() - t0, 3)

        rn, rc, rd = parse_midi_seconds(raw_mid)
        vn, vc, vd = parse_midi_seconds(v51_mid)
        pn, pc, pd = parse_midi_seconds(real_src)

        entry: dict[str, Any] = {
            "title": title,
            "bpm": bpm,
            "raw": compute_metrics(rn, rc, rd, label="Raw MIDI", inference_s=0.0, cold_total_s=0.0, model_size_mb=0.0),
            "v51": compute_metrics(vn, vc, vd, label="Timestral V5.1 (MIDI)", inference_s=infer_s, cold_total_s=infer_s, model_size_mb=forest_mb),
            "real_pianist": compute_metrics(pn, pc, pd, label="Real Concert Pianist", inference_s=None, cold_total_s=None, model_size_mb=0.0),
        }
        entry["v51"]["v51_stats"] = v51_stats

        hn: list[list[float]] = []
        hc: list[list[float]] = []
        if have_hz and args.humanizer_repo is not None and args.humanizer_models is not None:
            hz_mid = tmp_dir / f"{key}_humanizer.mid"
            hz_dt, hz_src_desc = _run_humanizer(
                args.humanizer_python, args.humanizer_repo, args.humanizer_models,
                raw_src, xml_src, hz_mid, composer, bpm, tmp_dir,
            )
            if hz_dt is not None and hz_mid.exists():
                hn, hc, hd = parse_midi_seconds(hz_mid)
                entry["humanizer_v1"] = compute_metrics(
                    hn, hc, hd, label="microbians/humanizer 1.0",
                    inference_s=None, cold_total_s=hz_dt, model_size_mb=hz_mb,
                )
                entry["note"] = f"unseen for V5.1; inside ASAP v1.0 for humanizer ({hz_src_desc})"

        if not args.skip_audio:
            rn_a, rc_a, _ = shift_to_zero(rn, rc)
            vn_a, vc_a, _ = shift_to_zero(vn, vc)
            pn_a, pc_a, _ = shift_to_zero(pn, pc)
            a_raw = render_clip(rn_a, rc_a, cache, CLIP_SEC)
            a_v51 = render_clip(vn_a, vc_a, cache, CLIP_SEC)
            a_real = render_clip(pn_a, pc_a, cache, CLIP_SEC)
            write_mp3(a_raw, args.out_dir / f"{key}_raw.mp3")
            write_mp3(a_v51, args.out_dir / f"{key}_v51.mp3")
            write_mp3(a_real, args.out_dir / f"{key}_real_pianist.mp3")
            if hn:
                hn_a, hc_a, _ = shift_to_zero(hn, hc)
                a_hz = render_clip(hn_a, hc_a, cache, CLIP_SEC)
                write_mp3(a_hz, args.out_dir / f"{key}_humanizer_v1.mp3")
                n18 = int(18.0 * SR)
                gap = np.zeros((int(1.0 * SR), 2), dtype=np.float32)
                seq = np.concatenate([fade_out_tail(a_v51[:n18], 0.4), gap, fade_out_tail(a_hz[:n18], 0.4)], axis=0)
                write_mp3(seq, args.out_dir / f"{key}_ab_v51_then_humanizer.mp3")

        results["pieces"][key] = entry
        print(f"Done: {title} (V5.1 {infer_s:.3f}s)")

    out_json = args.out_dir / "unseen_v51_vs_humanizer.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_json}")


if __name__ == "__main__":
    main()

"""Reproducible benchmark comparing baseline realization against rolling window Timestral curves."""

from __future__ import annotations

import argparse
import pathlib
import sys
import time
from typing import Sequence

from sheet2midi.ingest.musicxml import load_musicxml
from sheet2midi.midi.smf import parse_midi, verify_midi, write_midi
from sheet2midi.realize.dynamics import DynamicCurvePlanner
from sheet2midi.realize.performance import realize_score
from sheet2midi.realize.tempo import TempoMap
from sheet2midi.realize.timeline import build_play_notes, unroll_part_measures
from sheet2midi.realize.timestral_curves import (
    generate_timestral_curves,
    load_timestral_forecaster,
)
from sheet2midi.schema import ScoreIR


def _load_score(path: pathlib.Path) -> ScoreIR:
    if path.suffix.lower() == ".json":
        return ScoreIR.load_json(path)
    return load_musicxml(path)


def _std(vals: Sequence[float]) -> float:
    if len(vals) < 2:
        return 0.0
    m = sum(vals) / len(vals)
    return (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5


def _eval_score(path: pathlib.Path, model: object, model_name: str, strength: float, anchor: float, style_id: int) -> None:
    score = _load_score(path)
    print(f"\n================ {path.name} ================")

    t0 = time.perf_counter()
    base_perf = realize_score(score, ppq=960)
    base_ms = (time.perf_counter() - t0) * 1000.0
    base_info = parse_midi(write_midi(base_perf))
    base_notes = sorted(base_perf.tracks[0].notes, key=lambda n: (n.tick_on, n.pitch))
    base_vels = [n.velocity for n in base_notes]
    base_cc11 = sum(tr["cc_counts"].get("11", 0) for tr in base_info["tracks"])
    print(
        f"BASELINE: {base_ms:.1f}ms notes={base_info['total_notes']} "
        f"uniq_vel={len(set(base_vels))} vel={min(base_vels)}..{max(base_vels)} "
        f"std={_std(base_vels):.2f} CC11={base_cc11}"
    )

    p0 = score.parts[0]
    unr = unroll_part_measures(p0.measures)
    pns, slurs = build_play_notes(p0, unr)
    dyn = DynamicCurvePlanner(p0, unr)
    tmap = TempoMap(score, unr)

    tp0 = time.perf_counter()
    plan = generate_timestral_curves(
        pns,
        slurs,
        dyn,
        tmap.total_quarters,
        model_name=model_name,
        strength=strength,
        quantile=0.5,
        forecaster=model,
        instrument=p0.instrument,
        style_id=style_id,
        tempo_source=tmap,
        context_anchor=anchor,
    )
    tp_ms = (time.perf_counter() - tp0) * 1000.0
    n = len(plan.velocity_offsets)
    init_ctx = min(48, max(4, min(32, n // 2)))
    half = max(1, n // 2)
    mid_post = init_ctx + max(1, (n - init_ctx) // 2)
    h1_vel = _std(plan.velocity_offsets[:half])
    h2_vel = _std(plan.velocity_offsets[half:])
    vel_ret = (h2_vel / h1_vel) if h1_vel > 1e-6 else 1.0
    p1_vel = _std(plan.velocity_offsets[init_ctx:mid_post])
    p2_vel = _std(plan.velocity_offsets[mid_post:])
    vel_post_ret = (p2_vel / p1_vel) if p1_vel > 1e-6 else 1.0
    h1_cc = _std(plan.cc_offsets[:half])
    h2_cc = _std(plan.cc_offsets[half:])
    cc_ret = (h2_cc / h1_cc) if h1_cc > 1e-6 else 1.0
    p1_cc = _std(plan.cc_offsets[init_ctx:mid_post])
    p2_cc = _std(plan.cc_offsets[mid_post:])
    cc_post_ret = (p2_cc / p1_cc) if p1_cc > 1e-6 else 1.0
    print(
        f"ROLLING PLAN (steps={n}, windows={plan.window_count}, infer={tp_ms:.1f}ms): "
        f"vel_std h1={h1_vel:.2f} h2={h2_vel:.2f} ret={vel_ret:.2f} post_ret={vel_post_ret:.2f} | "
        f"cc_std h1={h1_cc:.2f} h2={h2_cc:.2f} ret={cc_ret:.2f} post_ret={cc_post_ret:.2f} | "
        f"log_ioi_std={_std(plan.log_ioi_ratios):.4f} art_std={_std(plan.articulation_scales):.4f}"
    )

    for q in (0.1, 0.5, 0.9):
        tt0 = time.perf_counter()
        tm_perf = realize_score(
            score,
            ppq=960,
            curve_model=model_name,
            curve_strength=strength,
            curve_quantile=q,
            curve_style_id=style_id,
            curve_anchor=anchor,
            curve_forecaster=model,
        )
        tm_ms = (time.perf_counter() - tt0) * 1000.0
        tm_info = parse_midi(write_midi(tm_perf))
        tm_issues = verify_midi(tm_info)
        tm_notes = sorted(tm_perf.tracks[0].notes, key=lambda n: (n.tick_on, n.pitch))
        tm_vels = [n.velocity for n in tm_notes]
        max_shift = (
            max(abs(a.tick_on - b.tick_on) for a, b in zip(base_notes, tm_notes))
            if len(base_notes) == len(tm_notes)
            else -1
        )
        tm_cc11 = sum(tr["cc_counts"].get("11", 0) for tr in tm_info["tracks"])
        print(
            f"TIMESTRAL q={q}: {tm_ms:.1f}ms issues={len(tm_issues)} "
            f"unclosed={tm_info['unclosed_notes']} notes={tm_info['total_notes']} "
            f"uniq_vel={len(set(tm_vels))} vel={min(tm_vels)}..{max(tm_vels)} "
            f"std={_std(tm_vels):.2f} max_tick_shift={max_shift} CC11={tm_cc11}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Benchmark rolling window Timestral curves against baseline.")
    parser.add_argument("scores", nargs="*", help="Optional score paths (.json, .musicxml, .mxl).")
    parser.add_argument("--model", default="timestral-5m", help="Timestral alias or local checkpoint path.")
    parser.add_argument("--device", default="cpu", help="Inference device (cpu, mps, cuda).")
    parser.add_argument("--strength", type=float, default=0.6, help="Curve strength from 0.0 to 1.0.")
    parser.add_argument("--anchor", type=float, default=0.65, help="Context anchor blend (0.0 to 1.0).")
    parser.add_argument("--style", type=int, default=0, help="Performer style ID.")
    args = parser.parse_args(argv)

    paths = (
        [pathlib.Path(p) for p in args.scores]
        if args.scores
        else [
            repo_root / "examples" / "solo_trumpet_expressive.json",
            repo_root / "examples" / "piano_polyphonic.musicxml",
        ]
    )

    try:
        t0 = time.perf_counter()
        model = load_timestral_forecaster(args.model, device=args.device)
        print(f"{args.model} cold load: {time.perf_counter() - t0:.2f}s")
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    for p in paths:
        _eval_score(p, model, args.model, args.strength, args.anchor, args.style)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

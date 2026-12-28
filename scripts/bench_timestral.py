import pathlib
import time

import numpy as np

from sheet2midi.ingest.musicxml import load_musicxml
from sheet2midi.ingest.trompetbox import import_charlier_js
from sheet2midi.midi.smf import parse_midi, verify_midi, write_midi
from sheet2midi.realize.dynamics import DynamicCurvePlanner
from sheet2midi.realize.performance import realize_score
from sheet2midi.realize.timeline import build_play_notes, unroll_part_measures
from sheet2midi.realize.timestral_curves import (
    build_expressive_seed,
    extract_score_covariates,
    load_timestral_forecaster,
)
from sheet2midi.schema import ScoreIR


def corr(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    t0 = time.perf_counter()
    model = load_timestral_forecaster("timestral-5m", device="cpu")
    load_sec = time.perf_counter() - t0
    print(f"Timestral-5M cold load: {load_sec:.2f}s")

    repo = pathlib.Path(str(pathlib.Path(__file__).resolve().parents[2] / "sheet2midi"))
    import os
    tb = pathlib.Path(os.environ.get("TROMPETBOX_DIR", str(pathlib.Path(__file__).resolve().parents[2] / "TrompetBox")))
    scores = [
        ("trumpet_fixture", ScoreIR.load_json(repo / "examples/solo_trumpet_expressive.json")),
        ("piano_fixture", load_musicxml(repo / "examples/piano_polyphonic.musicxml")),
        ("charlier_study_2", import_charlier_js(tb / "assets/charlier-study2.js", "2")),
    ]

    for label, sc in scores:
        print(f"\n================ {label} ================")
        tb0 = time.perf_counter()
        base_perf = realize_score(sc, ppq=960)
        base_ms = (time.perf_counter() - tb0) * 1000.0
        base_info = parse_midi(write_midi(base_perf))
        base_notes = sorted(base_perf.tracks[0].notes, key=lambda n: (n.tick_on, n.pitch))
        base_vels = np.array([n.velocity for n in base_notes], dtype=np.float64)
        base_cc11 = sum(tr["cc_counts"].get("11", 0) for tr in base_info["tracks"])
        base_cc1 = sum(tr["cc_counts"].get("1", 0) for tr in base_info["tracks"])
        print(
            f"BASELINE: {base_ms:.1f}ms notes={base_info['total_notes']} "
            f"uniq_vel={len(set(base_vels.tolist()))} vel={int(base_vels.min())}..{int(base_vels.max())} "
            f"std={base_vels.std():.2f} CC11={base_cc11} CC1={base_cc1}"
        )

        # Raw forecast diagnostics on part 0 BEFORE covariate blending
        p0 = sc.parts[0]
        unr = unroll_part_measures(p0.measures)
        pns, slurs = build_play_notes(p0, unr)
        dyn = DynamicCurvePlanner(p0, unr)
        total_q = unr[-1].global_start + unr[-1].length_quarters
        covs = extract_score_covariates(pns, slurs, dyn, total_q)
        total_len = len(covs[0])
        ctx_len = min(32, max(4, total_len // 3))
        pred_len = max(1, total_len - ctx_len)
        seed = build_expressive_seed(covs, ctx_len)
        ctx_arr = np.asarray([seed], dtype=np.float32)
        k_covs = np.asarray([[c[:ctx_len + pred_len] for c in covs]], dtype=np.float32)
        tf0 = time.perf_counter()
        fc = model.forecast(
            ctx_arr,
            prediction_length=pred_len,
            known_covariates=k_covs,
            clip_nonnegative=False,
        )
        fc_ms = (time.perf_counter() - tf0) * 1000.0
        med = fc.median.detach().cpu().numpy()[0]
        print(f"RAW FORECAST (T={total_len}, ctx={ctx_len}, pred={pred_len}, infer={fc_ms:.1f}ms):")
        names = ["vel_norm", "cc_norm", "rub_norm"]
        half = max(1, pred_len // 2)
        for ci, cname in enumerate(names):
            arr = med[ci]
            r_pitch = corr(arr, covs[0][ctx_len:ctx_len + pred_len])
            r_meter = corr(arr, covs[2][ctx_len:ctx_len + pred_len])
            r_slur = corr(arr, covs[3][ctx_len:ctx_len + pred_len])
            r_dyn = corr(arr, covs[4][ctx_len:ctx_len + pred_len])
            print(
                f"  {cname}: min={arr.min():.3f} max={arr.max():.3f} mean={arr.mean():.3f} "
                f"std={arr.std():.3f} (h1_std={arr[:half].std():.3f}, h2_std={arr[half:].std():.3f}) "
                f"corr(pitch={r_pitch:+.2f}, meter={r_meter:+.2f}, slur={r_slur:+.2f}, dyn={r_dyn:+.2f})"
            )

        # Quantile spread check
        q10 = fc.quantile(0.1).detach().cpu().numpy()[0][0]
        q90 = fc.quantile(0.9).detach().cpu().numpy()[0][0]
        print(f"  vel quantile spread (q90-q10 mean): {float((q90 - q10).mean()):.3f}")

        # End to end realize_score with Timestral quantiles 0.1, 0.5, 0.9
        for q in (0.1, 0.5, 0.9):
            tt0 = time.perf_counter()
            tm_perf = realize_score(
                sc,
                ppq=960,
                curve_model="timestral-5m",
                curve_strength=0.6,
                curve_quantile=q,
                curve_forecaster=model,
            )
            tm_ms = (time.perf_counter() - tt0) * 1000.0
            tm_info = parse_midi(write_midi(tm_perf))
            tm_issues = verify_midi(tm_info)
            tm_notes = sorted(tm_perf.tracks[0].notes, key=lambda n: (n.tick_on, n.pitch))
            tm_vels = np.array([n.velocity for n in tm_notes], dtype=np.float64)
            max_shift = (
                max(abs(a.tick_on - b.tick_on) for a, b in zip(base_notes, tm_notes))
                if len(base_notes) == len(tm_notes)
                else -1
            )
            tm_cc11 = sum(tr["cc_counts"].get("11", 0) for tr in tm_info["tracks"])
            tm_cc1 = sum(tr["cc_counts"].get("1", 0) for tr in tm_info["tracks"])
            print(
                f"TIMESTRAL q={q}: {tm_ms:.1f}ms issues={len(tm_issues)} "
                f"unclosed={tm_info['unclosed_notes']} notes={tm_info['total_notes']} "
                f"uniq_vel={len(set(tm_vels.tolist()))} vel={int(tm_vels.min())}..{int(tm_vels.max())} "
                f"std={tm_vels.std():.2f} max_tick_shift={max_shift} CC11={tm_cc11} CC1={tm_cc1}"
            )


if __name__ == "__main__":
    main()

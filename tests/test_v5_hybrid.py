"""Unit tests for V5 pure NumPy musicality floors, DP pedal, and hybrid realization."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from sheet2midi.ingest.musicxml import load_musicxml
from sheet2midi.midi.smf import parse_midi, verify_midi, write_midi
from sheet2midi.schema import ScoreIR
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)

from timestral_musicality.v5 import (
    V5ForestBundle,
    bar_phrase_phase,
    beat_feature_matrix,
    chord_spread_cap_ms,
    compute_dp_pedal,
    extract_score_table,
    find_repeated_phrases,
    foot_features,
    harmony_features,
    humanize_midi_v5,
    load_forest,
    realize_score_v5,
    rubato_of_composer,
    save_forest,
    voicing_features,
)

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"


def test_forest_exact_parity_all_model_types() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(160, 10)).astype(np.float32)
    x[5, 2] = np.nan  # exercise missing-value branch
    y_reg = x[:, 0] * 1.5 - x[:, 3] * 0.7 + rng.normal(scale=0.1, size=len(x))
    y_cls = (y_reg > 0.0).astype(np.int64)
    y_multi = np.stack([y_reg, -0.5 * y_reg], axis=1)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        m_hgr = HistGradientBoostingRegressor(max_iter=30, max_depth=4, random_state=0).fit(x, y_reg)
        p_hgr = save_forest(m_hgr, tmp / "hgr.npz")
        np.testing.assert_allclose(load_forest(p_hgr).predict(x), m_hgr.predict(x), atol=1e-4)

        m_hgc = HistGradientBoostingClassifier(max_iter=30, max_depth=4, random_state=0).fit(x, y_cls)
        p_hgc = save_forest(m_hgc, tmp / "hgc.npz")
        np.testing.assert_allclose(load_forest(p_hgc).predict(x), m_hgc.predict_proba(x)[:, 1], atol=1e-4)

        x_clean = np.nan_to_num(x, nan=0.0)
        m_et = ExtraTreesRegressor(n_estimators=20, min_samples_leaf=3, random_state=0).fit(x_clean, y_multi)
        p_et = save_forest(m_et, tmp / "et.npz")
        np.testing.assert_allclose(load_forest(p_et).predict(x_clean), m_et.predict(x_clean), atol=1e-4)


def test_score_features_and_harmony_shapes() -> None:
    score = ScoreIR.load_json(EX / "bach_prelude_c_bwv846.json")
    table, ids, m_nums, q_per_m = extract_score_table(score)
    assert len(table) > 100
    assert table.shape[1] == 16
    assert len(ids) == len(table)

    vf = voicing_features(table)
    assert vf.shape == (len(table), 44)
    assert np.isfinite(vf).all()

    bf, _ = beat_feature_matrix(table)
    assert bf.shape[1] == 48
    assert np.isfinite(bf).all()

    ff, chord_ids = foot_features(table, composer="Bach")
    assert ff.shape[1] == 59
    assert len(chord_ids) == len(table)

    # Check Krumhansl harmony & cyclic phase helper shapes
    chroma = np.eye(12)[:8]
    assert harmony_features(chroma, chroma).shape == (8, 28)
    assert bar_phrase_phase(np.linspace(0, 16, 8)).shape == (8, 8)
    chains = find_repeated_phrases(table, m_nums, q_per_m)
    assert isinstance(chains, list)


def test_dp_pedal_half_pedaling_and_baroque_touch() -> None:
    # Build a synthetic dense chromatic bass sequence that should trigger half pedaling
    n = 16
    table = np.zeros((n, 16), dtype=np.float32)
    table[:, 0] = np.arange(n) * 0.5
    table[:, 1] = 0.5
    table[:, 2] = 48 + np.arange(n)  # chromatic climb in low register
    table[:, 3] = 2.0
    table[::4, 5] = 1.0  # downbeats
    struck = np.arange(n, dtype=np.float64) * 0.5

    moves_rom = compute_dp_pedal(table, struck, wish=np.full(n, 0.85), amount=1.0)
    assert len(moves_rom) >= 4
    assert moves_rom[0] == (0.0, 0)
    assert moves_rom[-1][1] == 0
    assert any(v == 127 for _, v in moves_rom)
    assert any(10 <= v <= 90 for _, v in moves_rom), "Expected half pedal clear on chromatic blur"

    # Low wish (Baroque dry) should emit short light touches or minimal pedal
    moves_dry = compute_dp_pedal(table, struck, wish=np.full(n, -0.35), amount=1.0)
    assert moves_dry[-1][1] == 0
    assert len(moves_dry) >= 2


def test_composer_rubato_and_spread_helpers() -> None:
    assert rubato_of_composer("Bach") < rubato_of_composer("Schumann")
    assert rubato_of_composer(None, genre="baroque") < rubato_of_composer(None, genre="romantic")
    assert chord_spread_cap_ms("Bach") <= 8.0
    assert 20.0 <= chord_spread_cap_ms("Schumann") <= 28.0


def test_realize_score_v5_end_to_end_examples() -> None:
    bundle_dir = ROOT / "checkpoints" / "v5-forests"
    bundle = V5ForestBundle.load(bundle_dir) if bundle_dir.exists() else V5ForestBundle()

    for sc, def_bpm, composer in (
        (ScoreIR.load_json(EX / "bach_prelude_c_bwv846.json"), None, "Bach"),
        (ScoreIR.load_json(EX / "satie_gymnopedie_1.json"), None, "Satie"),
        (load_musicxml(EX / "schumann_traumerei.musicxml"), 64.0, "Schumann"),
    ):
        perf, stats = realize_score_v5(
            sc,
            forest_bundle=bundle,
            composer=composer,
            default_bpm=def_bpm,
        )
        with tempfile.TemporaryDirectory() as td:
            b = write_midi(perf, Path(td) / "out.mid")
            issues = verify_midi(parse_midi(b))
            assert issues == [], f"{composer} MIDI verify failed: {issues}"
        assert stats["pedal_dp_moves"] >= 2
        if composer == "Schumann" and bundle.asynchrony is not None:
            assert stats["async_applied"] is True
            assert 0.0 < stats["async_max_ms"] <= 30.0
        if composer == "Schumann" and bundle.voicing is not None:
            notes = sorted(perf.tracks[0].notes, key=lambda n: (n.tick_on, n.pitch))
            # Cluster notes within 35 ms ticks at default 64 BPM (~35 ticks)
            mel_v: list[int] = []
            acc_v: list[int] = []
            grp: list[object] = []
            last_t = -10**9
            for n in notes:
                if grp and n.tick_on - last_t > 40:
                    if len(grp) >= 2:
                        top = max(grp, key=lambda x: x.pitch)
                        mel_v.append(top.velocity)
                        acc_v.extend(x.velocity for x in grp if x is not top)
                    grp = [n]
                    last_t = n.tick_on
                else:
                    if not grp:
                        last_t = n.tick_on
                    grp.append(n)
            if mel_v and acc_v:
                sep = float(np.mean(mel_v) - np.mean(acc_v))
                assert sep >= 15.0, f"Expected strong Traumerei voicing separation, got {sep:.2f}"


def test_humanize_midi_v5_roundtrip() -> None:
    src = ROOT / "demo" / "midi" / "satie_gym1_original_raw.mid"
    if not src.exists():
        return
    bundle_dir = ROOT / "checkpoints" / "v5-forests"
    bundle = V5ForestBundle.load(bundle_dir) if bundle_dir.exists() else V5ForestBundle()
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "satie_humanized.mid"
        stats = humanize_midi_v5(
            src,
            out,
            forest_bundle=bundle,
            composer="Satie",
            genre="impressionist",
            bpm=74.0,
        )
        assert out.exists() and out.stat().st_size > 200
        assert stats["notes"] >= 70
        assert stats["pedal_dp_moves"] >= 4
        if bundle.asynchrony is not None:
            assert 0.0 < stats["async_max_ms"] <= 25.0
        issues = verify_midi(parse_midi(out.read_bytes()))
        assert issues == [], f"humanize_midi_v5 verify failed: {issues}"


def test_humanize_midi_v5_preserves_grace_and_compresses_spikes() -> None:
    import mido

    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "synthetic_grace_spikes.mid"
        out = Path(td) / "out.mid"
        mf = mido.MidiFile(type=1, ticks_per_beat=480)
        meta = mido.MidiTrack()
        meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(72.0), time=0))
        meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
        meta.append(mido.MetaMessage("end_of_track", time=0))
        mf.tracks.append(meta)

        tr = mido.MidiTrack()
        # Add 1 zero tick grace note followed by 16 notes with harsh synthetic velocity swings (std ~28)
        tr.append(mido.Message("note_on", note=72, velocity=50, time=0))
        tr.append(mido.Message("note_off", note=72, velocity=0, time=0))
        for i in range(16):
            v = 25 if (i % 2 == 0) else 105
            tr.append(mido.Message("note_on", note=60 + (i % 8), velocity=v, time=0))
            tr.append(mido.Message("note_off", note=60 + (i % 8), velocity=0, time=480))
        tr.append(mido.MetaMessage("end_of_track", time=0))
        mf.tracks.append(tr)
        mf.save(str(src))

        stats = humanize_midi_v5(src, out, composer="Rachmaninoff", bpm=72.0)
        assert stats["notes"] == 17, f"Expected zero tick grace note to be preserved (17), got {stats['notes']}"
        out_mf = mido.MidiFile(str(out))
        vels = [m.velocity for m in out_mf.tracks[1] if m.type == "note_on" and m.velocity > 0]
        assert float(np.std(vels)) < 18.0, f"Expected clean score driven dynamics (<18 std), got {np.std(vels):.2f}"

        out_keep = Path(td) / "out_keep.mid"
        stats_keep = humanize_midi_v5(src, out_keep, composer="Rachmaninoff", bpm=72.0, keep_input_vel=True)
        assert stats_keep["notes"] == 17
        out_mf_k = mido.MidiFile(str(out_keep))
        vels_k = [m.velocity for m in out_mf_k.tracks[1] if m.type == "note_on" and m.velocity > 0]
        assert float(np.std(vels_k)) < 20.0, f"Expected spike compression (<20 std), got {np.std(vels_k):.2f}"


def test_v5_strict_determinism() -> None:
    bundle_dir = ROOT / "checkpoints" / "v5-forests"
    bundle = V5ForestBundle.load(bundle_dir) if bundle_dir.exists() else V5ForestBundle()
    sc = ScoreIR.load_json(EX / "satie_gymnopedie_1.json")
    with tempfile.TemporaryDirectory() as td:
        p1, _ = realize_score_v5(sc, forest_bundle=bundle, composer="Satie", genre="impressionist")
        p2, _ = realize_score_v5(sc, forest_bundle=bundle, composer="Satie", genre="impressionist")
        b1 = write_midi(p1, Path(td) / "r1.mid")
        b2 = write_midi(p2, Path(td) / "r2.mid")
        assert b1 == b2, "realize_score_v5 must be byte for byte deterministic!"

        src_mid = ROOT / "demo" / "midi" / "satie_gym1_original_raw.mid"
        if src_mid.exists():
            m1 = Path(td) / "m1.mid"
            m2 = Path(td) / "m2.mid"
            humanize_midi_v5(src_mid, m1, forest_bundle=bundle, composer="Satie", genre="impressionist", bpm=74.0)
            humanize_midi_v5(src_mid, m2, forest_bundle=bundle, composer="Satie", genre="impressionist", bpm=74.0)
            assert m1.read_bytes() == m2.read_bytes(), "humanize_midi_v5 must be byte for byte deterministic!"

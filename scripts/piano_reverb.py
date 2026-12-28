"""Stereo concert hall convolution reverb built with pure NumPy."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

# Asymmetrical stereo early reflection taps in milliseconds (18ms to 74ms)
_EARLY_TAPS_MS_L: tuple[tuple[float, float], ...] = (
    (18.0, 1.00),
    (23.4, -0.82),
    (29.8, 0.74),
    (36.2, -0.66),
    (43.5, 0.58),
    (49.1, -0.52),
    (55.7, 0.46),
    (61.3, -0.40),
    (67.9, 0.34),
    (73.2, -0.29),
)

_EARLY_TAPS_MS_R: tuple[tuple[float, float], ...] = (
    (19.6, -0.96),
    (25.1, 0.80),
    (31.5, -0.71),
    (38.9, 0.63),
    (44.8, -0.56),
    (51.4, 0.50),
    (57.2, -0.44),
    (63.6, 0.38),
    (69.1, -0.32),
    (74.0, 0.27),
)


def _highpass_response(freqs: np.ndarray, cutoff_hz: float, order: int = 2) -> np.ndarray:
    safe_f = np.maximum(freqs, 1e-6)
    ratio = safe_f / cutoff_hz
    return (ratio ** order) / np.sqrt(1.0 + ratio ** (2 * order))


def _lowpass_response(freqs: np.ndarray, cutoff_hz: float, order: int = 2) -> np.ndarray:
    ratio = freqs / cutoff_hz
    return 1.0 / np.sqrt(1.0 + ratio ** (2 * order))


def _build_ir_uncached(
    sr: int,
    duration_s: float,
    rt60_mid: float,
    seed: int,
) -> np.ndarray:
    n_total = max(1, int(round(duration_s * sr)))
    ir = np.zeros((n_total, 2), dtype=np.float32)

    # 10 asymmetrical stereo early reflection taps between 18ms and 74ms
    early = np.zeros((n_total, 2), dtype=np.float64)
    for t_ms, amp in _EARLY_TAPS_MS_L:
        idx = int(round(t_ms * 0.001 * sr))
        if 0 <= idx < n_total:
            early[idx, 0] += amp
    for t_ms, amp in _EARLY_TAPS_MS_R:
        idx = int(round(t_ms * 0.001 * sr))
        if 0 <= idx < n_total:
            early[idx, 1] += amp

    # Soften early reflection edges slightly above 5.5 kHz so wooden walls sound natural
    n_early_fft = 1 << max(1, (min(n_total, int(round(0.12 * sr))) * 2).bit_length())
    early_len = min(n_total, n_early_fft)
    e_freqs = np.fft.rfftfreq(n_early_fft, d=1.0 / sr)
    e_spec = np.fft.rfft(early[:early_len], n=n_early_fft, axis=0)
    e_lp = _lowpass_response(e_freqs, 5500.0, order=2)
    e_hp = _highpass_response(e_freqs, 140.0, order=1)
    early_filt = np.fft.irfft(e_spec * (e_lp * e_hp)[:, None], n=n_early_fft, axis=0)[:early_len]
    early[:early_len] = early_filt

    # Enforce strict 18ms pre delay so zero phase filter ringing never blurs hammer attacks
    pre_delay_n = min(n_total, int(round(0.018 * sr)))
    if pre_delay_n > 0:
        early[:pre_delay_n] = 0.0
    er_fade_n = min(n_total - pre_delay_n, max(1, int(round(0.0005 * sr))))
    if er_fade_n > 0:
        early[pre_delay_n:pre_delay_n + er_fade_n] *= np.linspace(0.0, 1.0, er_fade_n)[:, None]

    # Late diffuse tail from 45ms to duration_s with deterministic decorrelated stereo noise
    tail_start = int(round(0.045 * sr))
    if tail_start < n_total:
        n_tail = n_total - tail_start
        rng = np.random.default_rng(seed)
        raw_noise = rng.standard_normal((n_tail, 2))

        # Keep FFT size efficient while still zero padding past 0.9s to prevent wraparound
        n_fft = 1 << n_tail.bit_length()
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

        noise_spec = np.fft.rfft(raw_noise, n=n_fft, axis=0)

        hp_160 = _highpass_response(freqs, 160.0, order=2)
        lp_xover = _lowpass_response(freqs, 3200.0, order=6)
        hp_xover = _highpass_response(freqs, 3200.0, order=6)
        lp_air = _lowpass_response(freqs, 6800.0, order=2)

        mid_band = np.fft.irfft(noise_spec * (hp_160 * lp_xover)[:, None], n=n_fft, axis=0)[:n_tail]
        high_band = np.fft.irfft(noise_spec * (hp_xover * lp_air)[:, None], n=n_fft, axis=0)[:n_tail]

        # Distinct exponential decay envelopes per band (60 dB drop = ln(1000) ~= 6.907755)
        t_tail = np.arange(n_tail, dtype=np.float64) / float(sr)
        decay_ln = 3.0 * np.log(10.0)
        rt60_high = 0.65 if abs(rt60_mid - 1.35) < 1e-6 else max(0.25, rt60_mid * (0.65 / 1.35))
        env_mid = np.exp(-decay_ln * t_tail / rt60_mid)
        env_high = np.exp(-decay_ln * t_tail / rt60_high)

        # Smooth raised cosine onset fade over 35ms so the tail blooms behind early taps
        fade_in_n = min(n_tail, max(1, int(round(0.035 * sr))))
        fade_in = np.ones(n_tail, dtype=np.float64)
        fade_in[:fade_in_n] = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_in_n)))

        tail = fade_in[:, None] * (mid_band * env_mid[:, None] + high_band * env_high[:, None] * 0.85)

        # Gentle post sum high pass below 160 Hz to keep bass chords clear after envelope modulation
        t_spec = np.fft.rfft(tail, n=n_fft, axis=0)
        tail = np.fft.irfft(t_spec * hp_160[:, None], n=n_fft, axis=0)[:n_tail]

        # Smooth end taper over final 60ms so impulse response closes cleanly at zero
        fade_out_n = min(n_tail, max(1, int(round(0.060 * sr))))
        tail[-fade_out_n:] *= (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_out_n))))[:, None]

        # Balance early reflections and late diffuse tail energy before global normalization
        early_norm = float(np.sqrt(0.5 * np.sum(early ** 2)))
        tail_norm = float(np.sqrt(0.5 * np.sum(tail ** 2)))
        if early_norm > 1e-12:
            early *= 0.34 / early_norm
        if tail_norm > 1e-12:
            tail *= 0.94 / tail_norm

        ir += early.astype(np.float32)
        ir[tail_start:] += tail.astype(np.float32)
    else:
        ir += early.astype(np.float32)

    # Global stereo L2 normalization for predictable wet mix scaling
    stereo_energy = float(np.sqrt(0.5 * np.sum(ir.astype(np.float64) ** 2)))
    if stereo_energy > 1e-12:
        ir /= np.float32(stereo_energy)

    return ir


@lru_cache(maxsize=8)
def _cached_ir(sr: int, duration_s: float, rt60_mid: float, seed: int) -> np.ndarray:
    ir = _build_ir_uncached(sr, duration_s, rt60_mid, seed)
    ir.setflags(write=False)
    return ir


def build_concert_hall_ir(
    sr: int = 48000,
    duration_s: float = 1.85,
    rt60_mid: float = 1.35,
    seed: int = 2026,
) -> np.ndarray:
    """Return a stereo (M, 2) float32 concert hall impulse response."""
    return _cached_ir(int(sr), float(duration_s), float(rt60_mid), int(seed)).copy()


def apply_concert_hall_reverb(
    buf: np.ndarray,
    sr: int = 48000,
    wet: float = 0.16,
    dry: float = 0.96,
    tail_fade_s: float = 0.45,
) -> np.ndarray:
    """Convolve a stereo (N, 2) float32 signal with the cached concert hall IR."""
    arr = np.asarray(buf, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected stereo array of shape (N, 2), got {arr.shape}")
    n_in = arr.shape[0]
    if n_in == 0:
        return arr.copy()

    ir = _cached_ir(int(sr), 1.85, 1.35, 2026)
    n_ir = ir.shape[0]
    n_fft = 1 << (n_in + n_ir - 1).bit_length()

    sig_spec = np.fft.rfft(arr, n=n_fft, axis=0)
    ir_spec = np.fft.rfft(ir, n=n_fft, axis=0)
    wet_raw = np.fft.irfft(sig_spec * ir_spec, n=n_fft, axis=0)[:n_in]

    # Gentle 0.12 L/R cross feed on the wet tail for natural envelopment
    cross = 0.12
    wet_stereo = np.empty((n_in, 2), dtype=np.float32)
    wet_stereo[:, 0] = ((1.0 - cross) * wet_raw[:, 0] + cross * wet_raw[:, 1]).astype(np.float32)
    wet_stereo[:, 1] = ((1.0 - cross) * wet_raw[:, 1] + cross * wet_raw[:, 0]).astype(np.float32)

    out = (np.float32(dry) * arr + np.float32(wet) * wet_stereo).astype(np.float32, copy=False)

    fade_n = min(n_in, int(round(tail_fade_s * sr)))
    if fade_n > 0:
        fade = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
        out[-fade_n:] *= fade[:, None]

    return out

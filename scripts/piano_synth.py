"""Physical Salamander Grand Piano synthesizer with continuous half pedaling,
velocity warmth filtering, sympathetic string resonance, and concert hall reverb.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

try:
    from piano_reverb import apply_concert_hall_reverb
except ImportError:
    from .piano_reverb import apply_concert_hall_reverb

SALAMANDER_LAYERS: tuple[int, ...] = (1, 4, 8, 12, 16)
SALAMANDER_PITCHES: tuple[str, ...] = ("C", "", "", "Ds", "", "", "Fs", "", "", "A")

# Natural log of 1e-4 cutoff threshold for damper decay integration
_ENV_CUTOFF_LOG = float(math.log(1e-4))


def _next_fast_len(n: int) -> int:
    """Return smallest integer >= n whose prime factors are only 2, 3, and 5."""
    target = max(1, int(n))
    best = 1 << (target - 1).bit_length()
    p5 = 1
    while p5 < best:
        p3 = p5
        while p3 < best:
            rem = (target + p3 - 1) // p3
            p2 = 1 << (rem - 1).bit_length() if rem > 1 else 1
            cand = p3 * p2
            if cand < best:
                best = cand
            p3 *= 3
        p5 *= 5
    return best


def salamander_sample(midi: int, velocity: int) -> tuple[str, float, float]:
    """Select the nearest Salamander sample filename, playback rate, and gain."""
    root = max(21, min(108, 21 + round((midi - 21) / 3) * 3))
    dynamic = max(0.01, min(1.0, velocity / 127.0))
    layer = min(SALAMANDER_LAYERS, key=lambda c: abs(c / 16.0 - dynamic))
    pitch = SALAMANDER_PITCHES[root % 12]
    fname = f"{pitch}{root // 12 - 1}v{layer}.mp3"
    rate = 2.0 ** ((midi - root) / 12.0)
    gain = min(1.35, dynamic / (layer / 16.0))
    return fname, rate, gain


def decode_mp3_stereo(path: Path, sr: int = 48000) -> np.ndarray:
    """Decode an MP3 file to a stereo (N, 2) float32 NumPy array via ffmpeg."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-f",
        "f32le",
        "-ac",
        "2",
        "-ar",
        str(int(sr)),
        "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy()


def apply_velocity_warmth(
    seg: np.ndarray,
    velocity: int,
    sr: int = 48000,
) -> np.ndarray:
    """Apply a smooth causal one pole low pass hammer warmth filter.

    Cutoff rises exponentially from 2.4 kHz at velocity 24 to 18 kHz (bypass)
    at velocity 82 and above so layer transitions blend naturally.
    """
    arr = np.asarray(seg, dtype=np.float32)
    if arr.size == 0 or velocity >= 82:
        return arr

    v = max(24.0, min(82.0, float(velocity)))
    u = (v - 24.0) / 58.0
    fc = 2400.0 * ((18000.0 / 2400.0) ** u)

    n_in = arr.shape[0]
    # Pad by ~10 time constants so causal one pole tail never wraps around
    pad_n = max(128, int(round(sr * (10.0 / (2.0 * math.pi * fc)))))
    n_fft = _next_fast_len(n_in + pad_n)

    n_rfft = n_fft // 2 + 1
    freqs = np.linspace(0.0, 0.5 * float(sr), n_rfft, dtype=np.float32)
    ratio = freqs * np.float32(1.0 / fc)
    # Causal one pole transfer function H(f) = 1 / (1 + j * f / fc)
    denom = np.float32(1.0) + ratio * ratio
    h = np.empty(n_rfft, dtype=np.complex64)
    h.real = np.float32(1.0) / denom
    h.imag = -ratio / denom

    if arr.ndim == 2:
        spec = np.fft.rfft(arr, n=n_fft, axis=0)
        spec *= h[:, None]
        filt = np.fft.irfft(spec, n=n_fft, axis=0)[:n_in]
    else:
        spec = np.fft.rfft(arr, n=n_fft)
        spec *= h
        filt = np.fft.irfft(spec, n=n_fft)[:n_in]

    filt_f32 = filt.astype(np.float32, copy=False)
    # Crossfade gently into full bypass between velocity 76 and 82
    if v > 76.0:
        wet = np.float32((82.0 - v) / 6.0)
        return arr * (np.float32(1.0) - wet) + filt_f32 * wet
    return filt_f32


def _damper_tau(cc64_val: float, midi: int) -> float:
    """Compute damper exponential decay time constant in seconds for a CC64 depth."""
    bass_frac = min(1.0, max(0.0, (60.0 - float(midi)) / 39.0))
    tau_up = 0.10 + bass_frac * 0.14
    pedal_depth = min(1.0, max(0.0, float(cc64_val) / 127.0))

    if pedal_depth <= 0.12:
        return tau_up
    if pedal_depth < 0.78:
        p = (pedal_depth - 0.12) / 0.66
        tau_half_top = 1.6 + bass_frac * 1.4
        return tau_up * ((tau_half_top / tau_up) ** p)
    return 4.5 + bass_frac * 3.5


def compute_half_pedal_envelope(
    t_rel: np.ndarray,
    cc64_sorted: list[tuple[float, float]],
    t_off: float,
    midi: int,
    max_end: float,
) -> np.ndarray:
    """Integrate a continuous half pedaling damper envelope after key release.

    Parameters
    ----------
    t_rel:
        Nonnegative sample times relative to key release `t_off` in seconds.
    cc64_sorted:
        Sustain pedal events sorted by ascending timestamp `(time_sec, value)`.
    t_off:
        Key release time in seconds.
    midi:
        MIDI pitch number (used for pitch dependent bass damper timing).
    max_end:
        Absolute stop time in seconds.

    Returns
    -------
    np.ndarray
        Float32 amplitude envelope matching the shape of `t_rel`.
    """
    t_arr = np.asarray(t_rel, dtype=np.float64)
    n_rel = t_arr.shape[0]
    env = np.zeros(n_rel, dtype=np.float32)
    if n_rel == 0:
        return env

    t_off_f = float(t_off)
    t_limit_rel = float(max_end) - t_off_f
    if t_limit_rel <= 0.0:
        return env

    end_idx = int(np.searchsorted(t_arr, t_limit_rel, side="left"))
    if end_idx <= 0:
        return env

    # Determine the active CC64 value at key release and collect future transitions
    current_val = 0.0
    changes: list[tuple[float, float]] = []
    for tc_raw, val_raw in cc64_sorted:
        tc = float(tc_raw)
        val = float(val_raw)
        if tc <= t_off_f + 1e-9:
            current_val = val
        elif tc < float(max_end):
            changes.append((tc - t_off_f, val))
        else:
            break

    # Build piecewise constant segments [seg_t0, seg_t1, cc64_val]
    seg_t0 = 0.0
    log_env = 0.0
    idx0 = 0
    total_rel_end = min(t_limit_rel, float(t_arr[end_idx - 1]) + 1e-12)

    change_idx = 0
    n_changes = len(changes)
    while idx0 < end_idx and log_env > _ENV_CUTOFF_LOG:
        if change_idx < n_changes:
            seg_t1 = min(total_rel_end, changes[change_idx][0])
            next_val = changes[change_idx][1]
            change_idx += 1
        else:
            seg_t1 = total_rel_end
            next_val = current_val

        if seg_t1 > seg_t0:
            tau = _damper_tau(current_val, midi)
            idx1 = int(np.searchsorted(t_arr, seg_t1, side="left"))
            if idx1 > end_idx:
                idx1 = end_idx
            if idx1 > idx0:
                seg_times = t_arr[idx0:idx1]
                seg_log = log_env - (seg_times - seg_t0) / tau
                alive = seg_log > _ENV_CUTOFF_LOG
                if np.all(alive):
                    env[idx0:idx1] = np.exp(seg_log).astype(np.float32)
                else:
                    alive_count = int(np.searchsorted(-seg_log, -_ENV_CUTOFF_LOG, side="left"))
                    if alive_count > 0:
                        env[idx0:idx0 + alive_count] = np.exp(seg_log[:alive_count]).astype(np.float32)
                    break
                idx0 = idx1

            log_env -= (seg_t1 - seg_t0) / tau
            seg_t0 = seg_t1

        current_val = next_val
        if seg_t0 >= total_rel_end:
            break

    return env


def _build_pedal_depth_envelope(
    n_samples: int,
    cc64_sorted: list[tuple[float, float]],
    sr: int,
) -> np.ndarray:
    """Build a click free sympathetic pedal depth envelope in [0, 1]."""
    if n_samples <= 0 or not cc64_sorted:
        return np.zeros(max(0, n_samples), dtype=np.float32)

    times = np.array([float(tc) for tc, _ in cc64_sorted], dtype=np.float64)
    vals = np.array([float(v) for _, v in cc64_sorted], dtype=np.float32)
    depths = np.clip((vals - np.float32(45.0)) / np.float32(82.0), 0.0, 1.0)
    if float(np.max(depths)) <= 1e-6:
        return np.zeros(n_samples, dtype=np.float32)

    event_idx = np.rint(times * float(sr)).astype(np.int64)
    raw = np.zeros(n_samples, dtype=np.float32)

    # Prepend the initial depth active at t <= 0
    prior = event_idx <= 0
    cur_val = float(depths[prior][-1]) if np.any(prior) else 0.0
    pos = 0
    for i in range(len(event_idx)):
        ev_i = int(event_idx[i])
        if ev_i <= 0:
            continue
        if ev_i >= n_samples:
            break
        if ev_i > pos and cur_val > 0.0:
            raw[pos:ev_i] = cur_val
        pos = ev_i
        cur_val = float(depths[i])
    if pos < n_samples and cur_val > 0.0:
        raw[pos:n_samples] = cur_val

    # Smooth transitions over 25ms using an O(N) moving average
    win = max(1, int(round(0.025 * sr)))
    if win <= 1 or n_samples <= win:
        return raw

    pad_l = win // 2
    pad_r = win - 1 - pad_l
    padded = np.pad(raw, (pad_l, pad_r), mode="edge").astype(np.float64)
    csum = np.empty(padded.shape[0] + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(padded, out=csum[1:])
    smoothed = (csum[win:] - csum[:-win]) / float(win)
    return np.clip(smoothed, 0.0, 1.0).astype(np.float32)


def add_sympathetic_resonance(
    buf: np.ndarray,
    cc64_sorted: list[tuple[float, float]],
    sr: int = 48000,
    amount: float = 0.048,
) -> np.ndarray:
    """Add subtle band limited sympathetic string bloom scaled by sustain pedal depth."""
    arr = np.asarray(buf, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected stereo array of shape (N, 2), got {arr.shape}")
    n_samples = arr.shape[0]
    if n_samples == 0 or amount <= 0.0 or not cc64_sorted:
        return arr.copy()

    ped_env = _build_pedal_depth_envelope(n_samples, cc64_sorted, sr)
    if float(np.max(ped_env)) <= 1e-6:
        return arr.copy()

    # Band limit between 240 Hz and 3400 Hz using gentle 2nd order Butterworth responses
    d_l = max(1, int(round(0.011 * sr)))
    d_r = max(1, int(round(0.015 * sr)))
    n_fft = _next_fast_len(n_samples + d_r + 1024)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr)).astype(np.float32)
    safe_f = np.maximum(freqs, np.float32(1e-6))

    r_hp = safe_f / np.float32(240.0)
    hp = (r_hp * r_hp) / np.sqrt(np.float32(1.0) + r_hp ** 4)
    r_lp = freqs / np.float32(3400.0)
    lp = np.float32(1.0) / np.sqrt(np.float32(1.0) + r_lp ** 4)
    bp = (hp * lp).astype(np.float32)

    spec = np.fft.rfft(arr, n=n_fft, axis=0)
    filtered = np.fft.irfft(spec * bp[:, None], n=n_fft, axis=0)[:n_samples].astype(np.float32, copy=False)

    # Delayed stereo bloom (11ms left, 15ms right) with light 0.18 cross feed
    del_l = np.zeros(n_samples, dtype=np.float32)
    del_r = np.zeros(n_samples, dtype=np.float32)
    if d_l < n_samples:
        del_l[d_l:] = filtered[:n_samples - d_l, 0]
    if d_r < n_samples:
        del_r[d_r:] = filtered[:n_samples - d_r, 1]

    cross = np.float32(0.18)
    inv_cross = np.float32(1.0) - cross
    gain = ped_env * np.float32(amount)

    out = arr.copy()
    out[:, 0] += (inv_cross * del_l + cross * del_r) * gain
    out[:, 1] += (inv_cross * del_r + cross * del_l) * gain
    return out


def render_piano_audio(
    notes: list[list[Any]],
    cc64: list[list[float]],
    salamander_dir: Path,
    clip_sec: float,
    *,
    sr: int = 48000,
    reverb_wet: float = 0.16,
    reverb_dry: float = 0.96,
    tail_fade_s: float = 0.65,
    sample_cache: dict[str, np.ndarray] | None = None,
    base_gain: float = 0.36,
) -> np.ndarray:
    """Render a stereo piano performance from MIDI notes and continuous CC64 events."""
    salamander_path = Path(salamander_dir)
    cache = sample_cache if sample_cache is not None else {}
    n_samples = max(0, int(round(float(clip_sec) * sr)))
    if n_samples == 0:
        return np.zeros((0, 2), dtype=np.float32)

    buf = np.zeros((n_samples, 2), dtype=np.float32)
    cc64_sorted = [(float(tc), float(val)) for tc, val in sorted(cc64, key=lambda x: x[0])]
    max_end = float(clip_sec)
    atk_n_default = max(1, int(round(0.002 * sr)))
    inv_sr = 1.0 / float(sr)

    for note in notes:
        t_on = max(0.0, float(note[0]))
        t_off = max(t_on + 0.05, float(note[1]))
        midi = int(note[2])
        vel = int(note[3])

        start_n = int(round(t_on * sr))
        if start_n >= n_samples:
            continue

        fname, rate, gain = salamander_sample(midi, vel)
        if fname not in cache:
            cache[fname] = decode_mp3_stereo(salamander_path / fname, sr=sr)
        src = cache[fname]

        max_out_len = n_samples - start_n
        src_max_len = int((src.shape[0] - 1) / float(rate))
        cap_len = min(max_out_len, src_max_len)
        if cap_len <= 16:
            continue

        hold_len = min(cap_len, max(0, int(round((t_off - t_on) * sr))))
        rel_cap_len = cap_len - hold_len

        if rel_cap_len > 0:
            t_rel_start = (hold_len / float(sr)) - (t_off - t_on)
            t_rel = np.maximum(0.0, t_rel_start + np.arange(rel_cap_len, dtype=np.float64) * inv_sr)
            rel_env = compute_half_pedal_envelope(t_rel, cc64_sorted, t_off, midi, max_end)
            nonzero = np.flatnonzero(rel_env > 0.0)
            rel_valid = int(nonzero[-1]) + 1 if nonzero.size > 0 else 0
            valid_len = hold_len + rel_valid
        else:
            rel_env = np.zeros(0, dtype=np.float32)
            rel_valid = 0
            valid_len = hold_len

        if valid_len <= 16:
            continue

        # Vectorized linear interpolation resampling for pitch shift
        if abs(float(rate) - 1.0) < 1e-6:
            seg = src[:valid_len]
        else:
            pos = np.arange(valid_len, dtype=np.float32) * np.float32(rate)
            max_src_pos = np.float32(src.shape[0] - 1)
            if pos[-1] >= max_src_pos:
                valid_len = int(np.searchsorted(pos, max_src_pos, side="left"))
                if valid_len <= 16:
                    continue
                pos = pos[:valid_len]
                if valid_len < hold_len:
                    hold_len = valid_len
                    rel_valid = 0
                else:
                    rel_valid = valid_len - hold_len

            idx0 = pos.astype(np.int32)
            frac = (pos - idx0)[:, None]
            seg = src[idx0]
            seg *= (np.float32(1.0) - frac)
            seg += src[idx0 + 1] * frac

        # Smooth hammer warmth filter to blend velocity layers seamlessly
        seg = apply_velocity_warmth(seg, vel, sr=sr)

        env = np.empty(valid_len, dtype=np.float32)
        scale = np.float32(gain * base_gain)
        env[:hold_len] = scale
        if rel_valid > 0:
            env[hold_len:hold_len + rel_valid] = rel_env[:rel_valid] * scale

        atk_n = min(valid_len, atk_n_default)
        if atk_n > 0:
            env[:atk_n] *= np.linspace(0.0, 1.0, atk_n, dtype=np.float32)

        buf[start_n:start_n + valid_len] += seg * env[:, None]

    # Subtle sympathetic string bloom driven by sustain pedal depth
    buf = add_sympathetic_resonance(buf, cc64_sorted, sr=sr, amount=0.048)

    # Apply stereo concert hall reverb and cosine tail fade out
    out = apply_concert_hall_reverb(
        buf,
        sr=sr,
        wet=reverb_wet,
        dry=reverb_dry,
        tail_fade_s=tail_fade_s,
    )
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


def match_active_rms(buf: np.ndarray, target_rms: float = 0.095) -> np.ndarray:
    """Scale a stereo buffer so its active region RMS matches `target_rms`."""
    arr = np.asarray(buf, dtype=np.float32)
    if arr.size == 0:
        return arr
    mono_abs = np.max(np.abs(arr), axis=1)
    active = arr[mono_abs > 0.005]
    if active.size == 0:
        return arr
    cur_rms = float(np.sqrt(np.mean(active.astype(np.float64) ** 2)))
    if cur_rms < 1e-6:
        return arr
    scale = min(4.0, float(target_rms) / cur_rms)
    return (arr * np.float32(scale)).astype(np.float32, copy=False)


def apply_master_limiter(buf: np.ndarray, max_peak: float = 0.88) -> np.ndarray:
    """Apply gentle soft saturation and peak ceiling limiting."""
    arr = np.asarray(buf, dtype=np.float32)
    if arr.size == 0:
        return arr
    drive = np.float32(1.15)
    tanh_denom = np.float32(math.tanh(1.15))
    soft = np.tanh(arr * drive) / tanh_denom
    peak = float(np.max(np.abs(soft)))
    if peak > float(max_peak) and peak > 1e-9:
        soft = soft * np.float32(float(max_peak) / peak)
    return soft.astype(np.float32, copy=False)

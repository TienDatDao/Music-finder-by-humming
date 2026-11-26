"""Waveform transforms and their expected effect on the MIDI contour."""

import librosa
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, fftconvolve, sosfilt, sosfiltfilt

from .feature_extractor import (
    FMAX, FMIN, FRAME_TIMES, PITCH_HOP, TARGET_LEN, TARGET_SR,
)


def warp_contour(midi, rate, valid_samples):
    """Map output frames to source frames without interpolating across gaps."""
    source_frames = FRAME_TIMES * rate * TARGET_SR / PITCH_HOP
    nearest = np.clip(np.rint(source_frames).astype(int), 0, len(midi) - 1)
    left = np.clip(np.floor(source_frames).astype(int), 0, len(midi) - 1)
    right = np.minimum(left + 1, len(midi) - 1)
    expected = midi[nearest].copy()
    interpolate = np.isfinite(midi[left]) & np.isfinite(midi[right])
    expected[interpolate] = (
        midi[left[interpolate]]
        + (midi[right[interpolate]] - midi[left[interpolate]])
        * (source_frames[interpolate] - left[interpolate])
    )
    expected[FRAME_TIMES > valid_samples / TARGET_SR] = np.nan
    return expected


def choose_pitch_shift(midi, steps, rng):
    pitched = midi[np.isfinite(midi)]
    low, high = librosa.hz_to_midi([FMIN, FMAX])
    # Allow the rounding precision of the source CSV at the pitch bounds.
    compatible = [
        step for step in steps
        if pitched.min() + step >= low - 0.001 and pitched.max() + step <= high + 0.001
    ]
    if not compatible:
        raise ValueError("no configured pitch shift keeps the contour in C2–C6")
    return float(rng.choice(compatible))


def choose_rate(midi, samples, rates, rng):
    voiced_times = FRAME_TIMES[np.isfinite(midi)]
    compatible = [
        rate for rate in rates
        if round(samples / rate) >= 3 * TARGET_SR
        and np.mean(voiced_times > TARGET_LEN * rate / TARGET_SR) <= 0.05
    ]
    if not compatible:
        raise ValueError("no configured rate preserves the required voiced duration")
    return float(rng.choice(compatible))


METHOD_PARAMETERS = {
    "pitch_shift": "semitones",
    "time_stretch": "rate",
    "gain": "gain_db",
    "gaussian_noise": "snr_db",
    "ambient_noise": "snr_db",
    "microphone_eq": "cutoff_hz",
    "dynamic_compression": "ratio",
    "room_reverb": "wet_mix",
}


def add_noise(signal, noise, midi, snr_db):
    sample_frames = np.rint(np.arange(len(signal)) / PITCH_HOP).astype(int)
    voiced = np.isfinite(midi[sample_frames])
    if not voiced.any():
        raise ValueError("no voiced region for noise calibration")
    source_rms = np.sqrt(np.mean(signal[voiced] ** 2))
    noise_rms = np.sqrt(np.mean(noise[voiced] ** 2))
    if source_rms == 0 or noise_rms == 0:
        raise ValueError("cannot calibrate noise against zero RMS")
    return signal + noise * (source_rms / noise_rms) * 10 ** (-snr_db / 20)


def ambient_noise(samples, rng):
    """Synthetic, slowly varying background with rumble and filtered room noise."""
    time = np.arange(samples) / TARGET_SR
    room = butter(2, (80, 1200), btype="bandpass", fs=TARGET_SR, output="sos")
    colored = sosfilt(room, rng.standard_normal(samples))
    movement = 1 + 0.45 * np.sin(2 * np.pi * 0.42 * time + rng.uniform(0, 2 * np.pi))
    rumble = 0.10 * np.sin(2 * np.pi * 50 * time + rng.uniform(0, 2 * np.pi))
    return colored * movement + rumble


def apply_compression(waveform, ratio):
    envelope = uniform_filter1d(np.abs(waveform), size=TARGET_SR // 40, mode="nearest")
    threshold = 0.35 * float(envelope.max())
    scale = (np.maximum(envelope, threshold) / threshold) ** (1 / ratio - 1)
    return waveform * scale, threshold


def apply_room_reverb(waveform, wet_mix):
    delays = [int(TARGET_SR * seconds) for seconds in (0.013, 0.022, 0.038, 0.061)]
    impulse = np.zeros(delays[-1] + 1)
    impulse[0] = 1 - wet_mix
    impulse[delays] = wet_mix * np.array([0.48, -0.24, 0.18, 0.10])
    return fftconvolve(waveform, impulse)[:len(waveform)]


def augment_waveform(waveform, midi, method, value, rng):
    """Apply exactly one method and return audio, valid length and expected MIDI."""
    params = {METHOD_PARAMETERS[method]: value}
    expected = midi.copy()
    if method == "pitch_shift":
        choose_pitch_shift(midi, [value], rng)
        signal = librosa.effects.pitch_shift(waveform, sr=TARGET_SR, n_steps=value)
        expected += value
    elif method == "time_stretch":
        choose_rate(midi, len(waveform), [value], rng)
        stretched = librosa.effects.time_stretch(waveform, rate=value)
        signal = stretched[:TARGET_LEN]
        params["cropped_samples"] = len(stretched) - len(signal)
        expected = warp_contour(midi, value, len(signal))
    elif method == "gain":
        signal = waveform * 10 ** (value / 20)
    elif method == "gaussian_noise":
        signal = add_noise(waveform, rng.standard_normal(len(waveform)), midi, value)
    elif method == "ambient_noise":
        signal = add_noise(waveform, ambient_noise(len(waveform), rng), midi, value)
        params["background"] = "synthetic_band_limited_noise_and_rumble"
    elif method == "microphone_eq":
        lowpass = butter(2, value, fs=TARGET_SR, output="sos")
        signal = sosfiltfilt(lowpass, waveform)
    elif method == "dynamic_compression":
        signal, params["threshold_amplitude"] = apply_compression(waveform, value)
    elif method == "room_reverb":
        signal = apply_room_reverb(waveform, value)
    else:
        raise ValueError(f"unknown transform {method}")

    valid_samples = len(signal)
    expected[FRAME_TIMES > valid_samples / TARGET_SR] = np.nan
    peak = float(np.max(np.abs(signal)))
    if not np.isfinite(signal).all() or peak <= 0:
        raise ValueError("transform produced invalid or silent audio")
    headroom = min(1.0, 0.98 / peak)
    params["headroom_gain_db"] = float(20 * np.log10(headroom))
    if method == "gain":
        params["effective_gain_db"] = value + params["headroom_gain_db"]
    result = np.zeros(TARGET_LEN, dtype=np.float32)
    result[:valid_samples] = signal * headroom
    return result, valid_samples, expected, params


def contour_metrics(expected, observed):
    target = np.isfinite(expected)
    observed_voiced = np.isfinite(observed)
    overlap = target & observed_voiced
    errors = np.abs(observed[overlap] - expected[overlap]) * 100
    return {
        "median_error_cents": float(np.median(errors)) if errors.size else None,
        "within_50_cents": float(np.sum(errors <= 50) / target.sum()) if target.any() else 0.0,
        "extra_voiced_frames": int((observed_voiced & ~target).sum()),
        "octave_error_frames": int(np.sum(errors >= 1100)),
    }

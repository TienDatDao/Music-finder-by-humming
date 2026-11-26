"""Render and verify two-stage augmentation against the actual output WAV."""

import librosa
import numpy as np

from .feature_extractor import FMAX, FMIN, FRAME_TIMES, TARGET_LEN, TARGET_SR, extract_pitch
from .transforms import augment_waveform, contour_metrics

MIN_CONTOUR_COVERAGE = 0.80

METHOD_PAIRS = {
    "audio": (
        ("gain", "gaussian_noise"),
        ("gain", "ambient_noise"),
        ("microphone_eq", "gain"),
        ("microphone_eq", "ambient_noise"),
        ("dynamic_compression", "gain"),
        ("room_reverb", "microphone_eq"),
    ),
    "vocal": (
        ("pitch_shift", "gain"),
        ("time_stretch", "gaussian_noise"),
        ("pitch_shift", "microphone_eq"),
        ("time_stretch", "gain"),
        ("pitch_shift", "time_stretch"),
        ("room_reverb", "gain"),
        ("pitch_shift", "ambient_noise"),
        ("dynamic_compression", "microphone_eq"),
    ),
    "melody": (
        ("pitch_shift", "time_stretch"),
        ("time_stretch", "gain"),
        ("pitch_shift", "gain"),
    ),
}

METHOD_VALUES = {
    "pitch_shift": (1, -1, 1.5, -1.5, 2, -2),
    "time_stretch": (0.96, 0.98, 1.03, 1.05, 1.08),
    "gain": (-1.5, -2.5, -3.5, -4.5),
    "gaussian_noise": (20, 22, 24, 27),
    "ambient_noise": (20, 22, 24, 27),
    "microphone_eq": (4400, 5000, 5600, 6200),
    "dynamic_compression": (1.3, 1.5, 1.8),
    "room_reverb": (0.06, 0.10, 0.14),
}

AUDIO_NOISE_VALUES = (30, 32, 34, 36)
CONSERVATIVE_VALUES = {
    "gain": (-1, -1.5, -2, -2.5, -3, -3.5, -4, -4.5, -5),
    "microphone_eq": (5000, 5300, 5600, 5900, 6200, 6500, 6800, 7100),
    "pitch_shift": (-1, -0.75, -0.5, -0.25, 0.25, 0.5, 0.75, 1),
}
RESCUE_VALUES = {
    "gain": tuple(value / 100 for value in range(-500, -99, 5)),
    "microphone_eq": tuple(range(5000, 7101, 25)),
    "pitch_shift": tuple(value / 8 for value in range(-8, 9) if abs(value) >= 2),
    "time_stretch": (0.98, 0.99, 1.01, 1.02, 1.03, 1.04),
    "dynamic_compression": (1.1, 1.2, 1.3, 1.4),
}
RESCUE_PAIRS = {
    "audio": (("microphone_eq", "gain"), ("dynamic_compression", "gain")),
    "vocal": (("microphone_eq", "gain"), ("pitch_shift", "gain"), ("dynamic_compression", "gain")),
    "melody": (("pitch_shift", "gain"), ("time_stretch", "gain")),
}


class CompositeRejected(ValueError):
    """All deterministic candidates failed augmentation or pitch checks."""

    def __init__(self, rejections):
        self.rejections = rejections
        super().__init__(
            f"all {len(rejections)} candidates rejected; last reason: {rejections[-1]['reason']}"
        )


def _candidate_parameters(pairs, rng, attempts, *, modality, conservative, rescue=False):
    # Try distinct method orders before reusing a pair with different parameters.
    values = dict(METHOD_VALUES)
    if modality == "audio":
        values.update(gaussian_noise=AUDIO_NOISE_VALUES, ambient_noise=AUDIO_NOISE_VALUES)
    if conservative:
        values.update(CONSERVATIVE_VALUES)
    if rescue:
        values.update(RESCUE_VALUES)
    visited = set()
    for _ in range(attempts):
        for index in rng.permutation(len(pairs)):
            pair = pairs[index]
            candidate = tuple((method, float(rng.choice(values[method]))) for method in pair)
            if candidate in visited:
                continue
            visited.add(candidate)
            yield candidate
            if len(visited) == attempts:
                return


def melody_envelope(voice_samples, expected):
    times = np.arange(voice_samples) / TARGET_SR
    return np.interp(times, FRAME_TIMES, np.isfinite(expected).astype(float)) ** 2


def _apply_candidate(waveform, expected, candidate, rng, gate_melody):
    steps = []
    for method, value in candidate:
        augmented, valid, expected, parameters = augment_waveform(
            waveform, expected, method, value, rng,
        )
        next_waveform = augmented[:valid]
        if valid == len(waveform) and np.array_equal(next_waveform, waveform):
            raise ValueError(f"{method} produced an unchanged waveform")
        waveform = next_waveform
        steps.append({"method": method, "parameters": parameters})
    if gate_melody:
        envelope = melody_envelope(valid, expected)
        if np.any(envelope < 1):
            augmented[:valid] *= envelope
            steps.append({"method": "voicing_gate", "parameters": {"envelope_power": 2}})
    pcm = np.floor(augmented.astype(np.float64) * 32768).astype(np.int16)
    return pcm, valid, expected, steps


def _measure_output(pcm, valid, expected):
    if np.any(pcm[valid:]) or np.max(np.abs(pcm.astype(np.int32))) >= 32760:
        raise ValueError("clipping or nonzero padding")
    frames = extract_pitch(pcm.astype(np.float32) / 32768, valid)
    hz = librosa.midi_to_hz(frames.midi[frames.voiced])
    if (
        not np.array_equal(frames.times, FRAME_TIMES)
        or np.any(frames.voiced & (frames.times > valid / TARGET_SR))
        or not np.array_equal(frames.voiced, np.isfinite(frames.midi))
        or not np.isfinite(frames.probability).all()
        or np.any((frames.probability < 0) | (frames.probability > 1))
        or not np.isfinite(frames.rms_dbfs).all()
        or np.any((hz < FMIN - 0.01) | (hz > FMAX + 0.01))
    ):
        raise ValueError("invalid pitch frames on the encoded waveform")
    return frames, contour_metrics(expected, frames.midi)


def quality_issues(quality):
    issues = []
    if quality["within_50_cents"] < MIN_CONTOUR_COVERAGE:
        issues.append("coverage_below_80_percent")
    if quality["median_error_cents"] is None or quality["median_error_cents"] > 25:
        issues.append("median_error_above_25_cents")
    if quality["octave_error_frames"]:
        issues.append("octave_error")
    if quality["extra_voiced_frames"] > 40:
        issues.append("over_40_extra_voiced_frames")
    return issues


def render_composite(
    source, midi, modality, seed, *, attempts=8, conservative=False, gate_melody=False, rescue=False,
):
    """Return (PCM16 samples, PitchFrames, metadata) for a verified composite.

    The source is the valid, unpadded float waveform; MIDI uses the repository's
    10 ms grid. Write the integer result directly as PCM_16 to preserve the
    samples used by pYIN. Mix pitch is measured on the actual mix and is gated
    against the transformed source contour, like the other modalities.
    """
    if modality not in METHOD_PAIRS:
        raise ValueError(f"unsupported modality: {modality}")
    if gate_melody and modality != "melody":
        raise ValueError("voicing gate is only defined for the synthetic melody")
    if not isinstance(attempts, int) or attempts < 1:
        raise ValueError("attempts must be a positive integer")
    waveform = np.asarray(source, dtype=np.float32)
    expected = np.asarray(midi, dtype=np.float64)
    if (
        waveform.ndim != 1 or not 3 * TARGET_SR <= waveform.size <= TARGET_LEN
        or not np.isfinite(waveform).all() or np.max(np.abs(waveform)) > 1
    ):
        raise ValueError("expected valid mono float audio with 3–10 seconds of samples")
    if expected.shape != FRAME_TIMES.shape or np.isinf(expected).any() or not np.isfinite(expected).any():
        raise ValueError("expected a 1,001-frame contour with voiced pitches")
    expected = np.where(FRAME_TIMES <= waveform.size / TARGET_SR, expected, np.nan)
    if not np.isfinite(expected).any():
        raise ValueError("source contains no voiced frames before the pad")

    rng = np.random.default_rng(seed)
    rejections = []
    pairs = METHOD_PAIRS[modality]
    if rescue:
        pairs = RESCUE_PAIRS[modality]
    elif conservative:
        pairs = (("pitch_shift", "gain"),) if modality == "melody" else (("microphone_eq", "gain"),)
    for attempt, candidate in enumerate(
        _candidate_parameters(
            pairs, rng, attempts, modality=modality, conservative=conservative, rescue=rescue,
        ), 1,
    ):
        description = [{"method": method, "value": value} for method, value in candidate]
        try:
            pcm, valid, contour, steps = _apply_candidate(waveform, expected, candidate, rng, gate_melody)
            frames, quality = _measure_output(pcm, valid, contour)
        except (ValueError, RuntimeError) as exc:
            rejections.append({"attempt": attempt, "methods": description, "reason": str(exc)})
            continue
        issues = quality_issues(quality)
        if issues:
            rejections.append({
                "attempt": attempt, "methods": description, "quality": quality,
                "reason": "measured pitch failed composite QC", "qc_issues": issues,
            })
            continue
        return pcm, frames, {
            "modality": modality,
            "methods": steps,
            "seed": int(seed),
            "attempt": attempt,
            "valid_samples": valid,
            "padded_samples": TARGET_LEN - valid,
            "pitch_origin": "measured_on_output",
            "quality": quality,
            "rejections": rejections,
        }
    raise CompositeRejected(rejections)

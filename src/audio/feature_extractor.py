"""Pitch extraction and the processed corpus's frame-level CSV format."""

import csv
from dataclasses import dataclass

import librosa
import numpy as np
from scipy.ndimage import median_filter

TARGET_SR = 16000
TARGET_LEN = 10 * TARGET_SR
PITCH_HOP = 160
PITCH_FRAME = 640
FMIN = float(librosa.note_to_hz("C2"))
FMAX = float(librosa.note_to_hz("C6"))
PITCH_FIELDS = (
    "time_sec", "f0_hz", "midi", "midi_relative", "voiced",
    "voiced_prob", "vocal_rms_dbfs",
)
FRAME_TIMES = np.arange(TARGET_LEN // PITCH_HOP + 1) * PITCH_HOP / TARGET_SR


@dataclass(frozen=True)
class PitchFrames:
    times: np.ndarray
    midi: np.ndarray
    voiced: np.ndarray
    probability: np.ndarray
    rms_dbfs: np.ndarray
    valid: np.ndarray

    @property
    def median_midi(self):
        return float(np.median(self.midi[self.voiced])) if self.voiced.any() else np.nan


def runs(mask):
    """Return half-open intervals for consecutive true values."""
    edges = np.diff(np.concatenate(([False], mask, [False])).astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def refine_pitch(f0, voiced, rms_dbfs):
    voiced = np.asarray(voiced, dtype=bool) & np.isfinite(f0) & (rms_dbfs > -50.0)
    midi = np.full(len(f0), np.nan)
    midi[voiced] = librosa.hz_to_midi(f0[voiced])
    original = midi.copy()

    # Correct octave jumps against the local 400 ms neighbourhood.
    for i in np.flatnonzero(voiced):
        delta = original[i] - np.nanmedian(original[max(0, i - 20):i + 21])
        if abs(delta) > 8:
            midi[i] = original[i] - 12 * round(delta / 12)

    for start, end in runs(~voiced):
        if start > 0 and end < len(f0) and end - start <= 10:
            midi[start:end] = np.interp(
                np.arange(start, end), [start - 1, end], [midi[start - 1], midi[end]]
            )
            voiced[start:end] = True

    for start, end in runs(voiced):
        if end - start < 6:
            voiced[start:end] = False
            midi[start:end] = np.nan
        elif end - start >= 9:
            midi[start:end] = median_filter(midi[start:end], size=9, mode="nearest")

    return midi, voiced


def extract_pitch(waveform, valid_samples):
    f0, flag, probability = librosa.pyin(
        waveform, fmin=FMIN, fmax=FMAX, sr=TARGET_SR,
        frame_length=PITCH_FRAME, hop_length=PITCH_HOP, center=True,
    )
    rms = librosa.feature.rms(
        y=waveform, frame_length=PITCH_FRAME, hop_length=PITCH_HOP, center=True,
    )[0]
    length = min(len(f0), len(rms))
    times = librosa.times_like(f0, sr=TARGET_SR, hop_length=PITCH_HOP)[:length]
    rms_dbfs = 20 * np.log10(rms[:length] + 1e-9)
    valid = times <= valid_samples / TARGET_SR
    midi, voiced = refine_pitch(f0[:length], flag[:length] & valid, rms_dbfs)
    return PitchFrames(times, midi, voiced, probability[:length], rms_dbfs, valid)


def write_pitch_csv(path, frames):
    def rounded(value, digits):
        return f"{value:.{digits}f}" if np.isfinite(value) else ""

    f0 = librosa.midi_to_hz(frames.midi)
    relative = frames.midi - frames.median_midi
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(PITCH_FIELDS)
        for i, time in enumerate(frames.times):
            writer.writerow([
                rounded(time, 3), rounded(f0[i], 2), rounded(frames.midi[i], 3),
                rounded(relative[i], 3), int(frames.voiced[i]),
                rounded(frames.probability[i], 3), rounded(frames.rms_dbfs[i], 1),
            ])


def read_pitch_csv(path, valid_samples, time_tolerance=0.0):
    """Validate the pitch schema and return a MIDI contour with NaNs in gaps."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        if tuple(next(reader, ())) != PITCH_FIELDS:
            raise ValueError("unexpected pitch CSV header")
        rows = list(reader)
    if len(rows) != len(FRAME_TIMES) or any(len(row) != len(PITCH_FIELDS) for row in rows):
        raise ValueError("expected 1,001 pitch rows with seven columns")

    time, hz, midi, relative, flags, probability, rms = np.asarray(rows).T
    if not np.allclose(time.astype(float), FRAME_TIMES, rtol=0, atol=1e-8):
        raise ValueError("pitch timestamps must follow the 10 ms frame grid")
    if not np.isin(flags, ["0", "1"]).all():
        raise ValueError("invalid voiced flag")
    voiced = flags == "1"
    if np.any(voiced & (FRAME_TIMES > valid_samples / TARGET_SR + time_tolerance)):
        raise ValueError("voiced frame after the valid audio interval")
    probabilities = probability.astype(float)
    if (
        not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
        or not np.isfinite(rms.astype(float)).all()
    ):
        raise ValueError("invalid voicing probability or RMS")

    contour = np.full(len(rows), np.nan)
    if any(np.any(values[~voiced] != "") for values in (hz, midi, relative)):
        raise ValueError("unvoiced pitch fields must be empty")
    if voiced.any():
        hz, midi, relative = (values[voiced].astype(float) for values in (hz, midi, relative))
        if (
            not np.isfinite(hz).all() or not np.isfinite(midi).all()
            or not np.isfinite(relative).all()
            or np.any((hz < FMIN - 0.01) | (hz > FMAX + 0.01))
            or not np.allclose(librosa.hz_to_midi(hz), midi, rtol=0, atol=0.004)
            or not np.allclose(midi - np.median(midi), relative, rtol=0, atol=0.002)
        ):
            raise ValueError("invalid or inconsistent voiced pitch")
        contour[voiced] = midi
    return contour

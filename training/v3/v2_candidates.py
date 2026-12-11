"""Reuse V2 pitch encoding and FAISS search for the V3 experiment."""

import numpy as np

from backend.runtime import pitch_tensor
from data.processed.audio_io import fit_length, preprocess_signal
from data.processed.settings import MIN_RMS_DBFS, MIN_SEC
from src.audio.feature_extractor import TARGET_LEN, TARGET_SR, extract_pitch


def extract_query(samples, sample_rate):
    """Encode one 3–10 s mono window as V2's relative pitch and voiced channels."""
    samples = np.asarray(samples)
    if samples.ndim != 1 or sample_rate != TARGET_SR:
        raise ValueError("Expected mono audio sampled at 16 kHz.")
    if not MIN_SEC * TARGET_SR <= len(samples) <= TARGET_LEN:
        raise ValueError("Expected an audio window between 3 and 10 seconds.")
    if samples.dtype == np.int16:
        samples = samples.astype(np.float32) / 32768.0
    elif np.issubdtype(samples.dtype, np.floating):
        samples = samples.astype(np.float32, copy=False)
    else:
        raise ValueError("Expected normalized floating-point audio or PCM16 samples.")
    if not np.isfinite(samples).all() or np.max(np.abs(samples)) < 1e-5:
        raise ValueError("Silent or invalid audio.")

    signal = preprocess_signal(samples)
    if not np.isfinite(signal).all():
        raise ValueError("Invalid audio after cleaning.")
    rms_db = 20 * np.log10(np.sqrt(np.mean(signal.astype(np.float64)**2)) + 1e-12)
    if rms_db < MIN_RMS_DBFS:
        raise ValueError("Audio is too quiet after cleaning.")
    peak = float(np.max(np.abs(signal)))
    if peak < 0.1:
        signal = signal * (0.1 / peak)

    # V2 preserves the original onset for queries of at most 10 seconds.
    frames = extract_pitch(fit_length(signal, TARGET_LEN), len(signal))
    return pitch_tensor(frames.times, frames.midi, frames.voiced, len(signal) / TARGET_SR)


def candidate_scores(service, tensor, duration_sec, track_positions, *, excluded_reference=None):
    """Return each track's best V2 cosine in the caller's sorted catalog order."""
    index, owners = service.duration_index(duration_sec)
    scores, positions = index.search(service.encode(tensor[None]), index.ntotal)
    valid = positions[0] >= 0
    references = owners[positions[0, valid]]
    similarities = scores[0, valid]
    if excluded_reference is not None:
        keep = references != excluded_reference
        references, similarities = references[keep], similarities[keep]
    per_track = np.full(int(track_positions.max()) + 1, -np.inf, dtype=np.float32)
    np.maximum.at(per_track, track_positions[references], similarities)
    return per_track

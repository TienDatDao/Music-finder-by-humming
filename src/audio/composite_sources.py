"""Select pitch-verified source chunks for each output modality."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .augmentation_io import load_source, read_wave
from .composite_augmentation import _measure_output, melody_envelope, quality_issues
from .feature_extractor import TARGET_LEN

BACKGROUND_ATTENUATION = (0, 12, 24, 36, 48)


@dataclass
class Source:
    key: str
    wave: Path
    pitch: Path
    signal: np.ndarray
    midi: np.ndarray
    fallback: dict


def baseline(signal, midi):
    padded = np.zeros(TARGET_LEN, dtype=np.int16)
    padded[:len(signal)] = np.floor(np.clip(signal, -0.98, 0.98) * 32768).astype(np.int16)
    return _measure_output(padded, len(signal), midi)[1]


def choose_source(data, key, row, modality):
    wave, pitch, signal, midi = load_source(data, key, row, full=True, modality=modality)
    if not np.isfinite(midi).any():
        raise ValueError("no voiced frames in the source")
    if modality == "vocal":
        return Source(key, wave, pitch, signal, midi, {}), False

    if modality == "audio":
        stem = wave.parent / "vocals.wav"
        if stem.resolve() != stem:
            raise ValueError("redirected vocal stem")
        vocals = read_wave(stem)[:len(signal)]
        for db in BACKGROUND_ATTENUATION:
            weight = np.float32(10 ** (-db / 20))
            candidate = signal if not db else (weight * signal + (1 - weight) * vocals)
            try:
                issues = quality_issues(baseline(candidate, midi))
            except ValueError:
                continue
            if not issues:
                fallback = {}
                if db:
                    fallback = {
                        "accompaniment_attenuation_db": db,
                        "reference_vocal": stem.relative_to(data).as_posix(),
                    }
                return Source(key, wave, pitch, candidate, midi, fallback), False
        raise ValueError("no mix or vocal-guided mix passed baseline pitch QC")

    for gate in (True, False):
        waveform = signal * melody_envelope(len(signal), midi) if gate else signal
        try:
            issues = quality_issues(baseline(waveform, midi))
        except ValueError:
            continue
        if not issues:
            detail = {"voicing_gate": True} if gate else {}
            return Source(key, wave, pitch, signal, midi, detail), gate
    raise ValueError("synthetic melody failed baseline pitch QC")

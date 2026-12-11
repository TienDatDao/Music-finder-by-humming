"""File validation and provenance for the augmentation pilot."""

import csv
import hashlib
import json
import math
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

from .feature_extractor import FRAME_TIMES, TARGET_LEN, TARGET_SR, read_pitch_csv, runs


MODALITY_SOURCES = {
    "vocal": ("vocals_path", "vocals.wav"),
    "audio": ("audio_path", "audio.wav"),
    "melody": ("melody_path", "melody.wav"),
}


def read_index(data, keys=None):
    selected = {}
    with (data / "processed" / "chunks_index.csv").open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            key = f"{row['track_id']}/{row['chunk_id']}"
            if keys is None or key in keys:
                if key in selected:
                    raise ValueError(f"duplicate chunk in index: {key}")
                selected[key] = row
    return selected


def read_wave(path):
    info = sf.info(path)
    if (info.format, info.subtype, info.channels, info.samplerate, info.frames) != (
        "WAV", "PCM_16", 1, TARGET_SR, TARGET_LEN,
    ):
        raise ValueError(f"{path.name} must be WAV PCM_16 mono at 16 kHz, exactly 10 s")
    waveform, _ = sf.read(path, dtype="float32")
    if waveform.shape != (TARGET_LEN,) or not np.isfinite(waveform).all():
        raise ValueError(f"invalid WAV samples in {path.name}")
    return waveform


def source_path(data, key, row, field, filename):
    path = data / "processed" / "songs" / key / filename
    if row[field] != path.relative_to(data).as_posix() or path.resolve() != path:
        raise ValueError(f"{field} does not identify the expected source file")
    return path


def load_source(data, key, row, *, full=False, modality="vocal"):
    if row is None or row["status"] != "ok":
        reason = row.get("reason") if row else "missing index row"
        raise ValueError(f"preprocessing rejected the chunk: {reason}")
    wav = source_path(data, key, row, *MODALITY_SOURCES[modality])
    pitch = source_path(data, key, row, "pitch_path", "pitch.csv")
    duration = float(row["orig_duration_sec"])
    if not math.isfinite(duration) or not 3 <= duration <= 10:
        raise ValueError("invalid original duration")
    waveform = read_wave(wav)
    valid_samples = round(duration * TARGET_SR)
    # The duration in the index is rounded to the nearest millisecond.
    midi = read_pitch_csv(pitch, valid_samples, time_tolerance=0.001)
    midi[FRAME_TIMES > valid_samples / TARGET_SR] = np.nan
    voiced = np.isfinite(midi)
    if not full and not voiced.any():
        raise ValueError("no voiced frames in the reference pitch")
    valid_frames = np.count_nonzero(FRAME_TIMES <= valid_samples / TARGET_SR)
    if not full and (
        voiced.sum() / valid_frames < 0.15 or not any(end - start >= 30 for start, end in runs(voiced))
    ):
        raise ValueError("insufficient voiced audio for the pilot (15% and a 300 ms run)")
    return wav, pitch, waveform[:valid_samples], midi


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_reference(source, destination, expected_hash):
    """Publish a byte-for-byte comparison reference without replacing an existing one."""
    if destination.is_symlink():
        raise ValueError(f"unexpected redirected reference: {destination.name}")
    if not destination.exists():
        with tempfile.TemporaryDirectory(prefix=".reference-", dir=destination.parent) as temp:
            staged = Path(temp) / destination.name
            shutil.copyfile(source, staged)
            if sha256(staged) != expected_hash:
                raise ValueError(f"source changed while copying {source.name}")
            try:
                os.link(staged, destination)
            except FileExistsError:
                pass
    if destination.is_symlink() or not destination.is_file() or sha256(destination) != expected_hash:
        raise ValueError(f"existing reference does not match the source: {destination.name}")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def checked_metadata(folder, identity):
    receipt = folder / "variants.json"
    if folder.is_symlink() or receipt.is_symlink() or not receipt.is_file():
        raise ValueError("existing method folder has no valid variants.json")
    saved = json.loads(receipt.read_text(encoding="utf-8"))
    if saved["identity"] != identity:
        raise ValueError("existing method folder has a different configuration or source")
    count, target = len(saved["variants"]), identity["target_count"]
    partial = identity.get("version") in {
        "full-v1", "full-v1-audio", "full-v1-melody",
    } and saved["status"] == "partial"
    if count != target and not (partial and 0 < count < target):
        raise ValueError("existing method folder has an unexpected variant count")
    expected = {receipt.name}
    for variant in saved["variants"]:
        for label, extension in [("audio", "wav"), ("pitch", "csv")]:
            name = f"{variant['stem']}.{extension}"
            path = folder / name
            if path.is_symlink() or not path.is_file() or sha256(path) != variant[f"{label}_sha256"]:
                raise ValueError(f"existing method folder has a missing or modified {name}")
            expected.add(name)
    if {path.name for path in folder.iterdir()} != expected:
        raise ValueError("existing method folder contains unexpected files")
    return saved

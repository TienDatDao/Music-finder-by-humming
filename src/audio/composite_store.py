"""Verify and append WAV/CSV pairs with an interruption-safe commit record."""

import json
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from .augmentation_io import now, read_wave, sha256, write_json
from .composite_augmentation import MIN_CONTOUR_COVERAGE, quality_issues
from .feature_extractor import TARGET_SR, read_pitch_csv, write_pitch_csv

QUOTAS = {"audio": 167, "vocal": 167, "melody": 166}
JOB = "composite-500-v1"
MANIFEST = "augmentation_manifest.json"
PAIR_FIELDS = (("audio", ".wav"), ("pitch", ".csv"))
ERRORS = (OSError, KeyError, RuntimeError, TypeError, ValueError)


def plain_path(path):
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f"Redirected path: {path}")
    return path


def retry_move(move, target):
    for attempt in range(4):
        try:
            move(target)
            return
        except PermissionError:
            if attempt == 3:
                raise
            time.sleep(0.15 * (attempt + 1))


def atomic_json(path, document, work):
    with tempfile.TemporaryDirectory(dir=work, prefix=".json-") as tmp:
        draft = Path(tmp) / "manifest.json"
        write_json(draft, document)
        retry_move(draft.replace, path)


def pair_paths(track, modality, ordinal):
    stem = f"{modality}_{ordinal:03d}"
    base = Path("data") / "augmented" / track / modality
    return {name: (base / (stem + suffix)).as_posix() for name, suffix in PAIR_FIELDS}


def read_manifest(folder, track, modality):
    path = plain_path(plain_path(folder) / MANIFEST)
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if (receipt["version"], receipt["track"], receipt["modality"], receipt["quota"]) != (
        JOB, track, modality, QUOTAS[modality],
    ):
        raise ValueError(f"Invalid existing manifest: {path}")
    if not isinstance(receipt["samples"], list) or len(receipt["samples"]) > receipt["quota"]:
        raise ValueError(f"Invalid existing sample count: {path}")
    return receipt


def validate_sample(folder, receipt, sample, ordinal, *, hashes):
    expected = pair_paths(receipt["track"], receipt["modality"], ordinal)
    if (
        any(sample[k] != path for k, path in expected.items())
        or len({item["method"] for item in sample["methods"]}) < 2
        or sample["pitch_origin"] != "measured_on_output"
        or quality_issues(sample["quality"])
    ):
        raise ValueError(f"Invalid sample entry: {folder} #{ordinal}")
    paths = [plain_path(folder / Path(expected[k]).name) for k, _ in PAIR_FIELDS]
    for path, (key, _) in zip(paths, PAIR_FIELDS):
        if not path.is_file() or (hashes and sha256(path) != sample[key + "_sha256"]):
            raise ValueError(f"Missing or changed file: {path}")
    return {path.name for path in paths}


def verified_files(folder, receipt, *, hashes=False):
    names = {MANIFEST}
    unique = set()
    for ordinal, sample in enumerate(receipt["samples"], 1):
        names.update(validate_sample(folder, receipt, sample, ordinal, hashes=hashes))
        if sample["audio_sha256"] in unique:
            raise ValueError(f"Duplicate WAV recorded in {folder}")
        unique.add(sample["audio_sha256"])
    if {path.name for path in folder.iterdir()} != names:
        raise ValueError(f"Unlisted or missing files in {folder}")
    return unique


def export_pair(work, pcm, frames, valid):
    wav, pitch = (plain_path(work / f"candidate{ext}") for _, ext in PAIR_FIELDS)
    sf.write(wav, pcm, TARGET_SR, subtype="PCM_16")
    decoded = read_wave(wav)
    if not np.array_equal(np.rint(decoded * 32768).astype(np.int16), pcm):
        raise ValueError("PCM round trip changed the measured signal")
    write_pitch_csv(pitch, frames)
    measured = read_pitch_csv(pitch, valid)
    if not np.allclose(measured, frames.midi, atol=0.000501, rtol=0, equal_nan=True):
        raise ValueError("exported contour differs from the measured pitch")
    return {"audio_sha256": sha256(wav), "pitch_sha256": sha256(pitch)}


class GroupStore:
    def __init__(self, folder, work, track, modality):
        self.folder = plain_path(folder)
        self.work = plain_path(work)
        self.pending = plain_path(work / "pending.json")
        self.manifest = plain_path(folder / MANIFEST)
        self.folder.mkdir(exist_ok=True)
        self.work.mkdir(parents=True, exist_ok=True)
        if self.manifest.is_file():
            self.receipt = read_manifest(folder, track, modality)
        else:
            if any(folder.iterdir()):
                raise ValueError(f"Unrecognized files without a manifest: {folder}")
            self.receipt = {
                "version": JOB, "track": track, "modality": modality,
                "quota": QUOTAS[modality], "threshold": MIN_CONTOUR_COVERAGE,
                "created_at": now(), "samples": [], "rejections": [], "source_rejections": [],
            }
            self.save()
        if self.pending.is_file():
            self.finish_pending()
        self.hashes = verified_files(folder, self.receipt, hashes=True)
        previous = [*self.receipt["samples"], *self.receipt.get("rejections", [])]
        self.receipt["request_cursor"] = max(
            [self.receipt.get("request_cursor", 0)] + [item.get("request", 0) for item in previous],
        )

    @property
    def remaining(self):
        return self.receipt["quota"] - len(self.receipt["samples"])

    def save(self):
        atomic_json(self.manifest, self.receipt, self.work)

    def reject(self, failures):
        self.receipt["additional_rejected"] = self.receipt.get("additional_rejected", 0) + len(failures)
        reasons = Counter(self.receipt.get("additional_reasons", {}))
        for item in failures:
            reasons.update(item.get("qc_issues") or [item["reason"]])
        self.receipt["additional_reasons"] = dict(reasons)

    def publish(self, sample):
        if self.pending.exists() or not self.remaining:
            raise RuntimeError("Unexpected publish state")
        if sample["audio_sha256"] in self.hashes:
            raise ValueError("duplicate_wav")
        ordinal = len(self.receipt["samples"]) + 1
        sample = {**sample, **pair_paths(self.receipt["track"], self.receipt["modality"], ordinal)}
        progress = {
            key: self.receipt[key] for key in (
                "request_cursor", "additional_rejected", "additional_reasons", "source_rejections",
            ) if key in self.receipt
        }
        atomic_json(self.pending, {"sample": sample, "ordinal": ordinal, "progress": progress}, self.work)
        self.finish_pending()
        self.hashes.add(sample["audio_sha256"])

    def finish_pending(self):
        document = json.loads(self.pending.read_text(encoding="utf-8"))
        receipts = self.receipt["samples"]
        ordinal, sample = document["ordinal"], document["sample"]
        if ordinal not in {len(receipts), len(receipts) + 1} or not 1 <= ordinal <= self.receipt["quota"]:
            raise ValueError(f"Unexpected pending pair index: {self.pending}")
        if ordinal == len(receipts) and receipts[ordinal - 1] != sample:
            raise ValueError(f"Pending pair conflicts with the manifest: {self.pending}")
        expected = pair_paths(self.receipt["track"], self.receipt["modality"], ordinal)
        # Verify both halves before moving either. A half already renamed is reusable.
        moves = []
        for name, suffix in PAIR_FIELDS:
            if sample[name] != expected[name]:
                raise ValueError(f"Invalid pending path: {sample[name]}")
            source = plain_path(self.work / f"candidate{suffix}")
            target = plain_path(self.folder / Path(expected[name]).name)
            present = target if target.exists() else source
            if not present.is_file() or sha256(present) != sample[name + "_sha256"]:
                raise ValueError(f"Pending pair is incomplete or changed: {present}")
            if present == source:
                moves.append((source, target))
        for source, target in moves:
            retry_move(source.rename, target)
        validate_sample(self.folder, self.receipt, sample, ordinal, hashes=False)
        if ordinal > len(receipts):
            receipts.append(sample)
            self.receipt.update(document["progress"])
        self.save()
        self.pending.unlink()

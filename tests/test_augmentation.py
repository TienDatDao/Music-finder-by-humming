import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from src.audio.augment import validate_keys
from src.audio.augmentation_io import checked_metadata, copy_reference, read_wave, sha256
from src.audio.feature_extractor import (
    FRAME_TIMES, TARGET_LEN, TARGET_SR, PitchFrames, extract_pitch, read_pitch_csv,
    write_pitch_csv,
)
from src.audio.transforms import (
    METHOD_PARAMETERS, augment_waveform, choose_pitch_shift, choose_rate,
    contour_metrics, warp_contour,
)


class AugmentationTests(unittest.TestCase):
    def test_reference_copy_is_exact_and_does_not_replace_existing_data(self):
        with tempfile.TemporaryDirectory() as temp:
            source, target = Path(temp) / "source.wav", Path(temp) / "original.wav"
            source.write_bytes(b"source waveform")
            expected = sha256(source)
            copy_reference(source, target, expected)
            copy_reference(source, target, expected)
            self.assertEqual(target.read_bytes(), source.read_bytes())
            target.write_bytes(b"different waveform")
            with self.assertRaisesRegex(ValueError, "does not match the source"):
                copy_reference(source, target, expected)
            self.assertEqual(target.read_bytes(), b"different waveform")
            self.assertEqual(sha256(source), expected)

    def test_explicit_chunk_limit(self):
        key = "track/chunk_01"
        self.assertEqual(validate_keys([key, key]), [key])
        for invalid in [[], ["../chunk_01"], [f"track/chunk_{i:02}" for i in range(5)]]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_keys(invalid)

    def test_warp_preserves_gap_and_padding(self):
        midi = np.full(FRAME_TIMES.size, np.nan)
        midi[100:200], midi[300:400] = 60, 65
        actual = warp_contour(midi, 1.1, 3 * TARGET_SR)
        self.assertEqual(actual[100], 60)
        self.assertTrue(np.isnan(actual[230]))
        self.assertEqual(actual[290], 65)
        self.assertTrue(np.isnan(actual[301:]).all())

    def test_shift_and_crop_guards(self):
        rng = np.random.default_rng(42)
        midi = np.full(FRAME_TIMES.size, 83.0)
        self.assertEqual(choose_pitch_shift(midi, [-2, 2], rng), -2)
        with self.assertRaises(ValueError):
            choose_pitch_shift(midi, [2], rng)
        self.assertEqual(choose_rate(midi, TARGET_LEN, [0.9, 1.1], rng), 1.1)
        with self.assertRaises(ValueError):
            choose_rate(midi, TARGET_LEN, [0.9], rng)

    def test_metrics_count_missing_target_pitch(self):
        expected = np.array([60.0, 64.0, 66.0, np.nan, 65.0])
        observed = np.array([60.25, np.nan, 78.0, 63.0, 65.0])
        metrics = contour_metrics(expected, observed)
        self.assertEqual(metrics["within_50_cents"], 0.5)
        self.assertEqual(metrics["median_error_cents"], 25)
        self.assertEqual(metrics["extra_voiced_frames"], 1)
        self.assertEqual(metrics["octave_error_frames"], 1)

    def test_csv_rejects_wrong_voicing_after_padding(self):
        valid = FRAME_TIMES <= 5.0
        voiced = valid.copy()
        voiced[-1] = True
        midi = np.where(voiced, 60.0, np.nan)
        frames = PitchFrames(
            FRAME_TIMES, midi, voiced, np.where(voiced, 0.8, 0.0), np.full(midi.size, -20.0), valid,
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pitch.csv"
            write_pitch_csv(path, frames)
            with self.assertRaisesRegex(ValueError, "after the valid"):
                read_pitch_csv(path, 5 * TARGET_SR)

    def test_waveform_and_pitch_round_trip(self):
        time = np.arange(5 * TARGET_SR) / TARGET_SR
        waveform = (0.3 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)
        source_midi = np.where(FRAME_TIMES <= 5, 57.0, np.nan)
        with tempfile.TemporaryDirectory() as temp:
            for method, value in [("pitch_shift", 2), ("time_stretch", 1.1)]:
                with self.subTest(method=method):
                    augmented, valid, target, _ = augment_waveform(
                        waveform, source_midi, method, value, np.random.default_rng(42),
                    )
                    audio_path, pitch_path = Path(temp) / "vocals.wav", Path(temp) / "pitch.csv"
                    sf.write(audio_path, augmented, TARGET_SR, subtype="PCM_16")
                    encoded = read_wave(audio_path)
                    self.assertFalse(np.any(encoded[valid:]))
                    self.assertLess(np.max(np.abs(encoded)), 0.999)
                    write_pitch_csv(pitch_path, extract_pitch(encoded, valid))
                    measured = read_pitch_csv(pitch_path, valid)
                    metrics = contour_metrics(target, measured)
                    self.assertGreaterEqual(metrics["within_50_cents"], 0.80)
                    self.assertLessEqual(metrics["median_error_cents"], 35)

    def test_all_timbre_methods_preserve_expected_contour_and_change_waveform(self):
        time = np.arange(5 * TARGET_SR) / TARGET_SR
        waveform = (0.3 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)
        source_midi = np.where(FRAME_TIMES <= 5, 57.0, np.nan)
        cases = {
            "gain": -3, "gaussian_noise": 38, "ambient_noise": 38, "microphone_eq": 4400,
            "dynamic_compression": 1.5, "room_reverb": 0.10,
        }
        self.assertEqual(METHOD_PARAMETERS.keys() - {"pitch_shift", "time_stretch"}, cases.keys())
        for method, value in cases.items():
            with self.subTest(method=method):
                augmented, valid, target, _ = augment_waveform(
                    waveform, source_midi, method, value, np.random.default_rng(42),
                )
                self.assertEqual(valid, len(waveform))
                self.assertFalse(np.array_equal(augmented[:valid], waveform))
                self.assertEqual(augmented.size, TARGET_LEN)
                self.assertFalse(np.any(augmented[valid:]))
                np.testing.assert_array_equal(target, source_midi)

    def test_receipt_reuse_detects_modified_pair(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            identity = {"key": "test/chunk_01", "target_count": 3}
            variants = []
            for i in range(3):
                stem = f"sample_{i + 1:02d}"
                audio, pitch = folder / f"{stem}.wav", folder / f"{stem}.csv"
                audio.write_bytes(f"sample{i}".encode())
                pitch.write_bytes(f"pitch{i}".encode())
                variants.append({"stem": stem, "audio_sha256": sha256(audio), "pitch_sha256": sha256(pitch)})
            (folder / "variants.json").write_text(json.dumps({
                "identity": identity, "status": "created", "variants": variants,
            }), encoding="utf-8")
            self.assertEqual(checked_metadata(folder, identity)["variants"], variants)
            pitch.unlink()
            with self.assertRaisesRegex(ValueError, "missing or modified"):
                checked_metadata(folder, identity)

import tempfile
import unittest
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from src.audio.augmentation_io import read_wave
from src.audio.composite_augmentation import (
    AUDIO_NOISE_VALUES, METHOD_PAIRS, CompositeRejected, _candidate_parameters,
    quality_issues, render_composite,
)
from src.audio.fast_viterbi import enable_for_worker
from src.audio.feature_extractor import (
    FRAME_TIMES, TARGET_LEN, TARGET_SR, read_pitch_csv, write_pitch_csv,
)


class CompositeAugmentationTests(unittest.TestCase):
    def setUp(self):
        original = librosa.sequence._viterbi
        self.addCleanup(setattr, librosa.sequence, "_viterbi", original)
        enable_for_worker()
        self.seconds = 4
        self.times = np.arange(self.seconds * TARGET_SR) / TARGET_SR
        self.midi = np.where(FRAME_TIMES <= self.seconds, 57.0, np.nan)

    def tone(self, hz):
        return (0.25 * np.sin(2 * np.pi * hz * self.times)).astype(np.float32)

    def test_80_percent_threshold_and_milder_audio_noise(self):
        quality = {
            "within_50_cents": 0.8, "median_error_cents": 25, "octave_error_frames": 0,
            "extra_voiced_frames": 40,
        }
        self.assertEqual(quality_issues(quality), [])
        self.assertIn("coverage_below_80_percent", quality_issues({**quality, "within_50_cents": 0.799}))
        cases = list(_candidate_parameters(
            METHOD_PAIRS["audio"], np.random.default_rng(42), 20, modality="audio", conservative=False,
        ))
        snrs = [value for pair in cases for method, value in pair if method.endswith("_noise")]
        self.assertTrue(snrs)
        self.assertTrue(all(value in AUDIO_NOISE_VALUES and value >= 30 for value in snrs))

    def test_composites_round_trip_as_paired_wav_and_pitch(self):
        with tempfile.TemporaryDirectory() as temp:
            for modality in ("audio", "vocal", "melody"):
                with self.subTest(modality=modality):
                    pcm, frames, metadata = render_composite(self.tone(220), self.midi, modality, 42)
                    self.assertEqual(pcm.dtype, np.int16)
                    self.assertEqual(pcm.size, TARGET_LEN)
                    self.assertEqual(len({step["method"] for step in metadata["methods"]}), 2)
                    self.assertEqual(metadata["pitch_origin"], "measured_on_output")
                    self.assertTrue(np.all(pcm[metadata["valid_samples"]:] == 0))
                    wav = Path(temp) / f"{modality}.wav"
                    csv = Path(temp) / f"{modality}.csv"
                    sf.write(wav, pcm, TARGET_SR, subtype="PCM_16")
                    np.testing.assert_array_equal(read_wave(wav), pcm.astype(np.float32) / 32768)
                    write_pitch_csv(csv, frames)
                    measured = read_pitch_csv(csv, metadata["valid_samples"])
                    np.testing.assert_allclose(measured, frames.midi, equal_nan=True, atol=0.0005)

    def test_mix_with_wrong_pitch_is_rejected(self):
        with self.assertRaises(CompositeRejected) as raised:
            render_composite(self.tone(330), self.midi, "audio", 42, attempts=2)
        self.assertEqual(len(raised.exception.rejections), 2)
        self.assertTrue(all(
            item["reason"] == "measured pitch failed composite QC"
            for item in raised.exception.rejections
        ))

    def test_seed_reuses_same_candidate_order_and_output(self):
        first = render_composite(self.tone(220), self.midi, "vocal", 76)
        second = render_composite(self.tone(220), self.midi, "vocal", 76)
        np.testing.assert_array_equal(first[0], second[0])
        self.assertEqual(first[2], second[2])

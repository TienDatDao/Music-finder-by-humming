import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import librosa
import numpy as np
import soundfile as sf

from src.audio.fast_viterbi import enable_for_worker
from src.audio.feature_extractor import PITCH_FIELDS, TARGET_SR
from src.audio.wav_export import export_wav


class WavExportTests(unittest.TestCase):
    def test_exports_three_full_length_pairs_with_separate_pitch(self):
        self.addCleanup(setattr, librosa.sequence, "_viterbi", librosa.sequence._viterbi)
        enable_for_worker()
        duration = 11.2
        input_sr = 22050
        mix_times = np.arange(round(duration * input_sr)) / input_sr
        vocal_times = np.arange(round(duration * TARGET_SR)) / TARGET_SR
        mix = 0.3 * np.sin(2 * np.pi * 220 * mix_times)
        vocal = (0.25 * np.sin(2 * np.pi * 330 * vocal_times)).astype(np.float32)
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "input.wav"
            sf.write(source, np.column_stack([mix, mix]), input_sr, subtype="PCM_16")
            output = Path(temp) / "output"
            with (
                patch("src.audio.wav_export.load_demucs", return_value=(object(), "cpu")),
                patch("src.audio.wav_export.separate_vocals", return_value=vocal),
            ):
                self.assertEqual(export_wav(source, output), output)
            self.assertEqual(len(list(output.iterdir())), 6)
            for stem, hz in (("audio", 220), ("vocal", 330), ("melody", 330)):
                with self.subTest(stem=stem):
                    info = sf.info(output / f"{stem}.wav")
                    self.assertEqual((info.samplerate, info.channels, info.subtype), (TARGET_SR, 1, "PCM_16"))
                    self.assertEqual(info.frames, len(vocal))
                    with (output / f"{stem}.csv").open(encoding="utf-8") as file:
                        reader = csv.DictReader(file)
                        self.assertEqual(tuple(reader.fieldnames), PITCH_FIELDS)
                        rows = list(reader)
                    self.assertAlmostEqual(float(rows[-1]["time_sec"]), duration)
                    observed = [float(row["f0_hz"]) for row in rows if row["voiced"] == "1"]
                    self.assertGreater(len(observed), 1000)
                    self.assertAlmostEqual(float(np.median(observed)), hz, delta=3)

            with self.assertRaises(FileExistsError):
                export_wav(source, output)

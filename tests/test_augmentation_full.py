import csv
import json
import tempfile
import unittest
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from src.audio.augmentation_full import run_full
from src.audio.augmentation_io import read_index
from src.audio.fast_viterbi import sparse_viterbi
from src.audio.feature_extractor import (
    FRAME_TIMES, TARGET_LEN, TARGET_SR, PitchFrames, write_pitch_csv,
)


class FullAugmentationTests(unittest.TestCase):
    def test_sparse_decoder_matches_dense_decoder_with_ties(self):
        rng = np.random.default_rng(42)
        for size in (2, 13, 40):
            emissions = rng.choice([0.0, 0.04, 0.8], size=(70, size))
            transitions = rng.choice([-708.0, -3.0, -1.0], size=(size, size))
            initial = rng.choice([-708.0, -2.0, -1.0], size=size)
            reference = librosa.sequence._viterbi(emissions, transitions, initial)
            actual = sparse_viterbi(emissions, transitions, initial)
            for observed, expected in zip(actual, reference):
                np.testing.assert_array_equal(observed, expected)

    def test_full_run_records_six_samples_progress_and_resumes(self):
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp).resolve()
            key = "song/chunk_01"
            source = data / "processed" / "songs" / key
            source.mkdir(parents=True)
            time = np.arange(TARGET_LEN) / TARGET_SR
            waveform = 0.3 * np.sin(2 * np.pi * 220 * time)
            sf.write(source / "vocals.wav", waveform, TARGET_SR, subtype="PCM_16")
            pitch = np.full(FRAME_TIMES.size, 57.0)
            voiced = np.ones(pitch.size, dtype=bool)
            frames = PitchFrames(
                FRAME_TIMES, pitch, voiced, np.ones(pitch.size), np.full(pitch.size, -20.0), voiced,
            )
            write_pitch_csv(source / "pitch.csv", frames)

            rows = [
                {
                    "track_id": "song", "chunk_id": "chunk_01", "status": "ok",
                    "reason": "", "orig_duration_sec": "10.000",
                    "vocals_path": f"processed/songs/{key}/vocals.wav",
                    "pitch_path": f"processed/songs/{key}/pitch.csv",
                },
                {
                    "track_id": "song", "chunk_id": "chunk_02", "status": "rejected",
                    "reason": "too_short", "orig_duration_sec": "1.000",
                    "vocals_path": "", "pitch_path": "",
                },
            ]
            with (data / "processed" / "chunks_index.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

            index = read_index(data)
            config = {"seed": 42, "variants_per_method": 6, "methods": {"gain": [-2, -3, -4, -5, -6, -7]}}
            self.assertEqual(run_full(data, index, config, 1), 0)
            run_dir = data / "augmentation_runs" / "full-v1"
            checkpoint = run_dir / "checkpoints" / f"{key}.json"
            original_checkpoint = checkpoint.read_bytes()
            self.assertEqual(len(json.loads(original_checkpoint)["results"][0]["variants"]), 6)
            self.assertEqual(run_full(data, index, config, 1), 0)
            self.assertEqual(checkpoint.read_bytes(), original_checkpoint)
            self.assertEqual(len(list((data / "augmented" / key / "gain").glob("*.wav"))), 6)
            progress = (run_dir / "progress.log").read_text(encoding="utf-8")
            self.assertIn("Đã duyệt 1/1 bài", progress)
            self.assertIn("6/6 mẫu lưu", progress)
            self.assertIn("too_short", progress)

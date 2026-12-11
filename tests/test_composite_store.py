"""Regression coverage for resuming a group with a partially published pair."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.audio.augmentation_io import sha256
from src.audio.composite_store import GroupStore


class CompositeStoreTests(unittest.TestCase):
    def test_resume_between_wav_and_csv_moves(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            folder, work = root / "audio", root / "work"
            store = GroupStore(folder, work, "song", "audio")
            wav, pitch = work / "candidate.wav", work / "candidate.csv"
            # These bytes exercise publishing and recovery; audio export is tested separately.
            wav.write_bytes(b"test wav")
            pitch.write_bytes(b"test pitch")
            sample = {
                "methods": [{"method": "microphone_eq"}, {"method": "gain"}],
                "pitch_origin": "measured_on_output",
                "quality": {
                    "within_50_cents": 0.9, "median_error_cents": 5,
                    "octave_error_frames": 0, "extra_voiced_frames": 0,
                },
                "audio_sha256": sha256(wav), "pitch_sha256": sha256(pitch),
                "request": 4,
            }
            store.receipt["request_cursor"] = 4
            store.reject([{"reason": "duplicate_wav"}])
            original_rename = Path.rename

            def interrupt_csv(source, target):
                if source == pitch:
                    raise OSError("interrupted before publishing CSV")
                return original_rename(source, target)

            with patch.object(Path, "rename", interrupt_csv), self.assertRaises(OSError):
                store.publish(sample)
            self.assertTrue((folder / "audio_001.wav").is_file())
            self.assertFalse((folder / "audio_001.csv").exists())

            resumed = GroupStore(folder, work, "song", "audio")
            self.assertEqual(resumed.remaining, 166)
            self.assertEqual(resumed.receipt["request_cursor"], 4)
            self.assertEqual(resumed.receipt["additional_rejected"], 1)
            self.assertEqual(sha256(folder / "audio_001.csv"), sample["pitch_sha256"])
            self.assertFalse(resumed.pending.exists())
            self.assertEqual(GroupStore(folder, work, "song", "audio").remaining, 166)

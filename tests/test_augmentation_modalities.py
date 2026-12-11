import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from src.audio.augmentation_batch import run_chunk
from src.audio.augmentation_io import MODALITY_SOURCES, sha256
from src.audio.feature_extractor import (
    FRAME_TIMES, TARGET_LEN, TARGET_SR, PitchFrames, read_pitch_csv, write_pitch_csv,
)


class AugmentationModalityTests(unittest.TestCase):
    def test_modalities_publish_colocated_outputs_with_separate_pitch_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp).resolve()
            output = data / "augmented"
            key = "song/chunk_01"
            source = data / "processed" / "songs" / key
            source.mkdir(parents=True)
            time = np.arange(TARGET_LEN) / TARGET_SR
            tone = np.sin(2 * np.pi * 220 * time)
            waveforms = {
                "vocal": 0.3 * tone,
                "audio": 0.12 * tone + 0.55 * np.sin(2 * np.pi * 400 * time),
                "melody": 0.2 * tone,
            }
            pitch = np.full(FRAME_TIMES.size, 57.0)
            voiced = np.ones(pitch.size, dtype=bool)
            frames = PitchFrames(
                FRAME_TIMES, pitch, voiced, np.ones(pitch.size), np.full(pitch.size, -20.0), voiced,
            )
            write_pitch_csv(source / "pitch.csv", frames)
            row = {
                "status": "ok", "orig_duration_sec": "10.000",
                "pitch_path": f"processed/songs/{key}/pitch.csv",
            }
            for modality, (field, filename) in MODALITY_SOURCES.items():
                sf.write(source / filename, waveforms[modality], TARGET_SR, subtype="PCM_16")
                row[field] = f"processed/songs/{key}/{filename}"
            config = {"seed": 42, "variants_per_method": 1, "methods": {"gain": [-3]}}
            vocal, = run_chunk(data, output, key, row, config, {}, full=True)
            self.assertEqual(vocal["status"], "created", vocal)

            with patch(
                "src.audio.augmentation_batch.extract_pitch",
                side_effect=AssertionError("audio should reuse verified vocal pitch"),
            ):
                audio, = run_chunk(data, output, key, row, config, {}, full=True, modality="audio")
            melody, = run_chunk(data, output, key, row, config, {}, full=True, modality="melody")
            for modality, result in (("audio", audio), ("melody", melody)):
                self.assertEqual(result["status"], "created", result)
                variant, = result["variants"]
                self.assertEqual(
                    variant["audio_path"], f"augmented/{key}/{modality}_gain/{modality}_sample_01.wav",
                )
                self.assertEqual(
                    sha256(data / result["identity"]["reference_audio"]),
                    sha256(source / f"{modality}.wav"),
                )
                midi = read_pitch_csv(data / variant["pitch_path"], TARGET_LEN)
                self.assertAlmostEqual(np.nanmedian(midi), 57.0, delta=0.3)
                resumed, = run_chunk(data, output, key, row, config, {}, full=True, modality=modality)
                self.assertEqual(resumed["status"], "reused")
            self.assertEqual(
                audio["variants"][0]["pitch_measurement"], "verified_existing_transformed_vocal_csv",
            )
            self.assertEqual(
                audio["variants"][0]["pitch_sha256"], vocal["variants"][0]["pitch_sha256"],
            )


if __name__ == "__main__":
    unittest.main()

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.audio.augmentation_vocal_names import migrate


def checksum(value):
    return hashlib.sha256(value).hexdigest()


class VocalNamesTests(unittest.TestCase):
    def fixture(self, data):
        run = data / "augmentation_runs" / "full-v1"
        track, chunk = "song", "chunk_01"
        folder = data / "augmented" / track / chunk
        method = folder / "gain"
        method.mkdir(parents=True)
        source = data / "processed" / "songs" / track / chunk
        source.mkdir(parents=True)
        (data / "processed" / "chunks_index.csv").write_text(
            "track_id,chunk_id\nsong,chunk_01\nsong,chunk_02\n", encoding="utf-8",
        )
        (source / "vocals.wav").write_bytes(b"vocals")
        (folder / "original.wav").write_bytes(b"vocals")
        (folder / "original.csv").write_bytes(b"pitch")
        (method / "sample_01.wav").write_bytes(b"variant")
        (method / "sample_01.csv").write_bytes(b"variant pitch")
        result = {
            "method": "gain",
            "status": "created",
            "identity": {
                "reference_audio": "augmented/song/chunk_01/original.wav",
                "reference_pitch": "augmented/song/chunk_01/original.csv",
                "source_audio": "processed/songs/song/chunk_01/vocals.wav",
                "source_audio_sha256": checksum(b"vocals"),
                "source_pitch_sha256": checksum(b"pitch"),
            },
            "variants": [{
                "stem": "sample_01",
                "audio_path": "augmented/song/chunk_01/gain/sample_01.wav",
                "pitch_path": "augmented/song/chunk_01/gain/sample_01.csv",
                "audio_sha256": checksum(b"variant"),
                "pitch_sha256": checksum(b"variant pitch"),
            }],
        }
        (method / "variants.json").write_text(json.dumps(result), encoding="utf-8")
        checkpoints = run / "checkpoints" / track
        checkpoints.mkdir(parents=True)
        ckpt = checkpoints / f"{chunk}.json"
        ckpt.write_text(json.dumps({
            "key": "song/chunk_01", "results": [{**result, "status": "reused"}],
        }), encoding="utf-8")

        skipped = folder.parent / "chunk_02"
        skipped.mkdir()
        (skipped / "original.wav").write_bytes(b"no voiced signal")
        (skipped / "original.csv").write_bytes(b"no voiced pitch")
        (checkpoints / "chunk_02.json").write_text(json.dumps({
            "key": "song/chunk_02",
            "results": [{
                "status": "skipped",
                "reference_audio": "augmented/song/chunk_02/original.wav",
                "reference_pitch": "augmented/song/chunk_02/original.csv",
            }],
        }), encoding="utf-8")

        (run / "active.lock").write_bytes(b"\0")
        summary = run / "summary-1.json"
        summary.write_text(json.dumps({
            "version": "full-v1",
            "songs_in_index": 1,
            "chunks_in_index": 2,
            "stats": {"songs": 1, "chunks": 2},
        }), encoding="utf-8")
        return folder, ckpt, summary

    def test_partial_rename_and_repeat(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder).resolve()
            parent, checkpoint, _ = self.fixture(data)
            method = parent / "vocal_gain"
            (parent / "gain").rename(method)
            (method / "sample_01.wav").rename(method / "vocal_sample_01.wav")
            (parent / "original.wav").rename(parent / "vocal_original.wav")

            migrate(data)
            record = json.loads(checkpoint.read_text(encoding="utf-8"))
            result = record["results"][0]
            self.assertEqual(result["status"], "reused")
            self.assertEqual(result["variants"][0]["audio_path"],
                             "augmented/song/chunk_01/vocal_gain/vocal_sample_01.wav")
            self.assertEqual(result["identity"]["reference_pitch"],
                             "augmented/song/chunk_01/vocal_original.csv")
            self.assertEqual(result["identity"]["source_audio"],
                             "processed/songs/song/chunk_01/vocals.wav")
            receipt = json.loads((method / "variants.json").read_text(encoding="utf-8"))
            self.assertEqual(receipt, {**result, "status": "created"})
            self.assertEqual((method / "vocal_sample_01.csv").read_bytes(), b"variant pitch")
            self.assertEqual((parent.parent / "chunk_02" / "vocal_original.wav").read_bytes(),
                             b"no voiced signal")
            saved = checkpoint.read_bytes()
            migrate(data)
            self.assertEqual(checkpoint.read_bytes(), saved)
            self.assertEqual((data / result["identity"]["source_audio"]).read_bytes(), b"vocals")

    def test_no_completion_summary_changes_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder).resolve()
            parent, _, summary = self.fixture(data)
            summary.unlink()
            with self.assertRaisesRegex(ValueError, "no completion summary"):
                migrate(data)
            self.assertTrue((parent / "original.wav").is_file())
            self.assertTrue((parent / "gain" / "sample_01.wav").is_file())

    def test_conflict_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder).resolve()
            parent, _, _ = self.fixture(data)
            conflict = parent / "gain" / "vocal_sample_01.wav"
            conflict.write_bytes(b"conflict")
            with self.assertRaisesRegex(ValueError, "Expected exactly one"):
                migrate(data)
            self.assertEqual(conflict.read_bytes(), b"conflict")
            self.assertEqual((parent / "gain" / "sample_01.wav").read_bytes(), b"variant")

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from src.audio.augmentation_followup import (
    PAIR_BYTES,
    bytes_needed,
    completed_summary,
    run_stage,
    stage_dir,
    write_report,
)


def save_summary(directory, songs, expected_chunks, completed_chunks, name="summary-01.json"):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(json.dumps({
        "songs_in_index": songs,
        "chunks_in_index": expected_chunks,
        "stats": {"songs": songs, "chunks": completed_chunks},
    }), encoding="utf-8")
    return path


class AugmentationFollowupTests(unittest.TestCase):
    def test_completion_requires_full_counts_and_ignores_unreadable_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            save_summary(directory, 2, 3, 2)
            (directory / "summary-02.json").write_text("{", encoding="utf-8")
            self.assertIsNone(completed_summary(directory, (2, 3)))
            valid = save_summary(directory, 2, 3, 3, "summary-03.json")
            self.assertEqual(completed_summary(directory, (2, 3))[0], valid)
            self.assertIsNone(completed_summary(directory, (3, 3)))

    def test_completed_stage_is_not_launched_again(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            saved = save_summary(stage_dir(root, "audio"), 1, 2, 2)
            with patch("src.audio.augmentation_followup.run_child") as child:
                result = run_stage(root, "audio", [], (1, 2), 48, 8, 1, Mock())
            self.assertEqual(result[0], saved)
            child.assert_not_called()

    def test_disk_estimate_excludes_processed_checkpoints_and_no_voice_variants(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                {"track_id": "song", "chunk_id": "voiced", "status": "ok", "midi_median": "57"},
                {"track_id": "song", "chunk_id": "quiet", "status": "ok", "midi_median": ""},
            ]
            expected_difference = 48 * PAIR_BYTES
            self.assertEqual(bytes_needed(rows, root, 48) - bytes_needed(rows, root, 0), expected_difference)
            directory = root / "checkpoints" / "song"
            directory.mkdir(parents=True)
            (directory / "voiced.json").touch()
            self.assertEqual(bytes_needed(rows, root, 48), bytes_needed(rows[1:], root, 48))

    def test_report_records_partial_variants_and_reference_meanings(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio = stage_dir(root, "audio")
            directory = audio / "checkpoints" / "song"
            directory.mkdir(parents=True)
            (directory / "chunk.json").write_text(json.dumps({
                "results": [{"status": "partial", "method": "gain", "variants": [{}, {}]}],
            }), encoding="utf-8")
            report = write_report(
                root, (1, 1), {"variants_per_method": 6, "methods": {"gain": []}},
                {}, "Dừng khi chạy thử.",
            ).read_text(encoding="utf-8")
            self.assertIn("| audio | Chưa hoàn tất | — | 1 | 2 | 0 | 1 | 0 | 0 |", report)
            self.assertIn("| `gain` | 0 | 2 | 0 |", report)
            self.assertIn("cao độ tham chiếu từ giọng hát", report)

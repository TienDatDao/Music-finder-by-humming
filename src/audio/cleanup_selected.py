"""Remove verified generated artifacts for songs outside an explicit selection."""

import argparse
import csv
import json
import re
import shutil
import stat
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from .augmentation_full import exclusive_run
from .augmentation_io import sha256
from .composite_pilot import ROOT, selected_tracks
from .transforms import METHOD_PARAMETERS

KINDS = {"audio": "audio", "vocal": "vocals", "melody": "melody"}


def checked(path, root):
    if (
        not path.is_relative_to(root) or path == root or path.resolve() != path
        or getattr(path.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise ValueError(f"Unexpected or redirected path: {path}")
    return path


def safe_source_copy(path, source):
    if not source.is_file() or source.resolve() != source or sha256(path) != sha256(source):
        raise ValueError(f"Cannot verify original as an intact reference copy: {path}")


def inventory(data, folder):
    files = []
    for chunk in sorted(folder.iterdir()):
        checked(chunk, folder)
        if not chunk.is_dir() or not re.fullmatch(r"chunk_[0-9]+", chunk.name):
            raise ValueError(f"Unrecognized chunk directory: {chunk}")
        original = data / "processed" / "songs" / folder.name / chunk.name
        for item in sorted(chunk.iterdir()):
            checked(item, folder)
            if item.is_file():
                pattern = re.fullmatch(r"(?:(audio|vocal|melody)_)?original\.(wav|csv)", item.name)
                if not pattern:
                    raise ValueError(f"Unrecognized file at chunk level: {item}")
                kind, extension = pattern[1] or "vocal", pattern[2]
                canonical = f"{KINDS[kind]}.wav" if extension == "wav" else "pitch.csv"
                safe_source_copy(item, original / canonical)
                files.append((item, f"{kind} · bản sao tham chiếu"))
                continue
            kind, _, stem = item.name.partition("_")
            if kind not in KINDS or stem not in METHOD_PARAMETERS:
                kind, stem = "vocal", item.name
            if stem not in METHOD_PARAMETERS or not item.is_dir():
                raise ValueError(f"Unrecognized method directory: {item}")
            receipt = checked(item / "variants.json", folder)
            metadata = json.loads(receipt.read_text(encoding="utf-8"))
            if metadata["key"] != f"{folder.name}/{chunk.name}" or metadata["method"] != stem:
                raise ValueError(f"Unexpected augmentation receipt: {receipt}")
            actual = {child.name for child in item.iterdir()}
            expected = {receipt.name}
            for variant in metadata["variants"]:
                for field in ("audio_path", "pitch_path"):
                    artifact = data / variant[field]
                    if artifact.parent != item or not re.fullmatch(
                        r"(?:(?:vocal|audio|melody)_)?sample_[0-9]+\.(wav|csv)", artifact.name,
                    ):
                        raise ValueError(f"Unexpected file in augmentation receipt: {artifact}")
                    checked(artifact, folder)
                    if not artifact.is_file():
                        raise ValueError(f"Missing augmentation artifact: {artifact}")
                    expected.add(artifact.name)
                    files.append((artifact, kind))
            if actual != expected:
                raise ValueError(f"Unlisted files in {item}: {sorted(actual - expected)}")
            files.append((receipt, f"{kind} · metadata"))
    return files


def write_manifest(root, destination, selection, inventory_by_folder, status):
    counts = Counter(label for entries in inventory_by_folder.values() for _, label in entries)
    with tempfile.TemporaryDirectory(dir=root, prefix=".cleanup-manifest-") as tmp:
        staged = Path(tmp) / destination.name
        with staged.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write("# Manifest dọn dữ liệu augmentation\n\n")
            handle.write(
                "Tiêu chí giữ là 30 dòng dữ liệu đầu tiên của `data/metadata.csv`. Mỗi đường dẫn dưới đây "
                "thuộc một bài ngoài danh sách giữ và nằm trong thư mục `data/augmented/`. "
                "Các bản tham chiếu được đối chiếu checksum với tệp nguồn trước khi dọn.\n\n"
                "Checkpoint `full-v1` là lịch sử của kho cũ. Các mục đã dọn trong manifest "
                "sẽ không còn ở đường dẫn ghi trong checkpoint.\n\n"
            )
            handle.write("## Danh sách bài giữ lại\n\n")
            for position, (track, title) in enumerate(selection.items(), 1):
                handle.write(f"{position}. {title} · `{track}`\n")
            handle.write("\n## Số lượng file theo nhóm\n\n")
            for label, count in sorted(counts.items()):
                handle.write(f"- {label} · {count:,} file\n")
            handle.write("\n## Danh sách đầy đủ\n")
            for folder, entries in inventory_by_folder.items():
                state = status[folder]
                handle.write(f"\n### {folder.name} — {state}\n\n")
                for path, label in entries:
                    file_state = state
                    if state.startswith("lỗi"):
                        file_state = "còn trên ổ đĩa" if path.exists() else "đã xóa"
                    handle.write(f"- `{path.relative_to(root).as_posix()}` · {label} · {file_state}\n")
        staged.replace(destination)


def clean(root, selection_file, apply):
    data = root / "data"
    output = checked(data / "augmented", data)
    metadata = data / "metadata.csv"
    selection = selected_tracks(selection_file, metadata)
    with metadata.open(newline="", encoding="utf-8-sig") as handle:
        ids = [row["track_id"] for row in csv.DictReader(handle)]
    if list(selection) != ids[:30]:
        raise ValueError("Selection must match the first 30 metadata rows in order")

    manifest = root / "cleanup_manifest.md"
    if apply and manifest.exists():
        raise ValueError(f"Manifest already exists: {manifest}")
    run_root = data / "augmentation_runs"
    with ExitStack() as stack:
        for name in ("full-v1", "full-v1-audio", "full-v1-melody", "followup-v1"):
            lock = run_root / name / "active.lock"
            if lock.is_file():
                checked(lock, data)
                stack.enter_context(exclusive_run(lock))

        all_folders = {}
        for folder in sorted(output.iterdir()):
            if not checked(folder, output).is_dir() or folder.name not in ids:
                raise ValueError(f"Unexpected augmented entry: {folder}")
            all_folders[folder.name] = folder
        if not set(selection) <= all_folders.keys():
            raise ValueError("One or more selected track folders are missing")

        targets = [folder for name, folder in all_folders.items() if name not in selection]
        if not targets:
            raise ValueError("All folders already match the selected set")
        plans = {folder: inventory(data, folder) for folder in targets}
        count = sum(map(len, plans.values()))
        wavs = sum(path.suffix == ".wav" for files in plans.values() for path, _ in files)
        csvs = sum(path.suffix == ".csv" for files in plans.values() for path, _ in files)
        print(f"Giữ {len(selection)} bài · dọn {len(targets)} bài · {wavs} WAV, {csvs} CSV, {count} file tổng", flush=True)
        if not apply:
            return

        status = {folder: "đã xác minh, chờ xóa" for folder in targets}
        write_manifest(root, manifest, selection, plans, status)
        print(f"Manifest đã ghi trước khi xóa · {manifest}", flush=True)
        try:
            for i, folder in enumerate(targets, 1):
                try:
                    checked(folder, output)
                    shutil.rmtree(folder)
                except OSError as exc:
                    status[folder] = f"lỗi khi xóa ({exc})"
                    raise
                status[folder] = "đã xóa"
                if i % 5 == 0 or i == len(targets):
                    print(f"Đã xóa {i}/{len(targets)} thư mục ngoài danh sách", flush=True)
            if {path.name for path in output.iterdir()} != set(selection):
                raise ValueError("Remaining augmented folders do not match the selection")
        finally:
            write_manifest(root, manifest, selection, plans, status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--songs-file", type=Path, required=True)
    parser.add_argument("--apply", action="store_true", help="Permanently delete the verified folders.")
    args = parser.parse_args()
    try:
        clean(ROOT, args.songs_file, args.apply)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"Cleanup stopped: {exc}\n")


if __name__ == "__main__":
    main()

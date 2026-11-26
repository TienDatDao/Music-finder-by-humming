"""Name completed full-v1 vocal artifacts explicitly and migrate their receipts."""

import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from .augmentation_full import exclusive_run

KEY = re.compile(r"[A-Za-z0-9_-]+/chunk_[0-9]+")
STEM = re.compile(r"(?:vocal_)?(sample_[0-9]+)")
METHODS = {
    "pitch_shift", "time_stretch", "gain", "gaussian_noise", "ambient_noise",
    "microphone_eq", "dynamic_compression", "room_reverb",
}


def read_json(path):
    if path.is_symlink():
        raise ValueError(f"Unexpected redirected file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path, value, scratch):
    descriptor, name = tempfile.mkstemp(prefix="vocal-naming-", suffix=".tmp", dir=scratch)
    staged = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def checked_dir(path):
    if path.resolve() != path:
        raise ValueError(f"Unexpected redirected directory: {path}")
    return path


def checked_location(old, new, *, folder=False):
    if old.is_symlink() or new.is_symlink():
        raise ValueError(f"Unexpected redirected artifact: {old} or {new}")
    if old.exists() == new.exists():
        raise ValueError(f"Expected exactly one of {old} and {new}")
    path = old if old.exists() else new
    if folder:
        if not checked_dir(path).is_dir():
            raise ValueError(f"Expected method directory: {path}")
    elif not path.is_file():
        raise ValueError(f"Expected artifact file: {path}")
    return path


def source_layout(data, run_dir):
    with (data / "processed" / "chunks_index.csv").open(newline="", encoding="utf-8-sig") as handle:
        keys = [f"{row['track_id']}/{row['chunk_id']}" for row in csv.DictReader(handle)]
    if not keys or len(set(keys)) != len(keys) or any(not KEY.fullmatch(key) for key in keys):
        raise ValueError("Missing, duplicate or invalid chunk keys in the current index")
    totals = {"chunks": len(keys), "songs": len({key.split("/")[0] for key in keys})}
    summaries = sorted(run_dir.glob("summary-*.json"), reverse=True)
    if not summaries:
        raise ValueError("The vocal run has no completion summary. Nothing was renamed.")
    summary = read_json(summaries[0])
    if (
        summary.get("version") != "full-v1"
        or any(summary.get(f"{item}_in_index") != count for item, count in totals.items())
        or any(summary.get("stats", {}).get(item) != count for item, count in totals.items())
    ):
        raise ValueError("The vocal completion summary does not match the entire chunk index")
    return keys


def reference_paths(docs, parent, data):
    for docs_item in docs:
        for item in (docs_item, docs_item.get("identity", {})):
            for field, extension, checksum in (
                ("reference_audio", "wav", "source_audio_sha256"),
                ("reference_pitch", "csv", "source_pitch_sha256"),
            ):
                if field not in item:
                    continue
                old = parent / f"original.{extension}"
                new = parent / f"vocal_original.{extension}"
                old_rel, new_rel = (path.relative_to(data).as_posix() for path in (old, new))
                if item[field] not in (old_rel, new_rel):
                    raise ValueError(f"Unexpected reference in {parent}: {item[field]}")
                item[field] = new_rel
                yield old, new, item.get(checksum)


def normalize_variants(result, parent, data):
    method = result.get("method")
    if method not in METHODS:
        raise ValueError(f"Invalid vocal method: {method}")
    before, after = parent / method, parent / f"vocal_{method}"
    seen, artifacts = set(), []
    for variant in result["variants"]:
        matched = STEM.fullmatch(variant["stem"])
        if not matched or matched[1] in seen:
            raise ValueError(f"Invalid or duplicate sample stem: {variant['stem']}")
        stem = matched[1]
        seen.add(stem)
        for field, extension, checksum in (
            ("audio_path", "wav", "audio_sha256"), ("pitch_path", "csv", "pitch_sha256"),
        ):
            old_name, new_name = f"{stem}.{extension}", f"vocal_{stem}.{extension}"
            allowed = {
                (folder / name).relative_to(data).as_posix()
                for folder in (before, after) for name in (old_name, new_name)
            }
            if variant[field] not in allowed:
                raise ValueError(f"Unexpected sample path: {variant[field]}")
            variant[field] = (after / new_name).relative_to(data).as_posix()
            artifacts.append((old_name, new_name, variant[checksum]))
        variant["stem"] = f"vocal_{stem}"
    return before, after, artifacts


def check_renamed_file(current, target, expected_hash):
    if current == target and expected_hash is not None:
        actual = hashlib.sha256(current.read_bytes()).hexdigest()
        if actual != expected_hash:
            raise ValueError(f"Checksum mismatch on already renamed file: {target}")


def migrate_method(result, parent, data, scratch):
    before, after, artifacts = normalize_variants(result, parent, data)
    folder = checked_location(before, after, folder=True)
    receipt_path = folder / "variants.json"
    receipt = read_json(receipt_path)
    original_receipt = json.dumps(receipt, sort_keys=True)
    normalize_variants(receipt, parent, data)
    list(reference_paths([receipt], parent, data))
    if receipt != {**result, "status": receipt["status"]} or (
        receipt["status"] != result["status"]
        and not (receipt["status"] == "created" and result["status"] == "reused")
    ):
        raise ValueError(f"Receipt does not match checkpoint: {receipt_path}")

    present = {receipt_path.name}
    for old_name, new_name, checksum in artifacts:
        current = checked_location(folder / old_name, folder / new_name)
        check_renamed_file(current, folder / new_name, checksum)
        present.add(current.name)
    unknown = {entry.name for entry in folder.iterdir()} - present
    if unknown:
        raise ValueError(f"Unexpected files in {folder}: {', '.join(sorted(unknown))}")
    if folder == before:
        folder.rename(after)
    for old_name, new_name, _ in artifacts:
        old, new = after / old_name, after / new_name
        if old.exists():
            old.rename(new)
    if json.dumps(receipt, sort_keys=True) != original_receipt:
        atomic_json(after / "variants.json", receipt, scratch)


def migrate_chunk(data, output, checkpoints, scratch, key):
    parent = checked_dir(output / key)
    checkpoint = checked_dir(checkpoints / key.split("/")[0]) / (key.split("/")[1] + ".json")
    record = read_json(checkpoint)
    if record["key"] != key:
        raise ValueError(f"Unexpected checkpoint key: {checkpoint}")
    original_record = json.dumps(record, sort_keys=True)
    references = {}
    for old, new, checksum in reference_paths(record["results"], parent, data):
        earlier = references.get((old, new))
        if earlier is not None and checksum is not None and earlier != checksum:
            raise ValueError(f"Conflicting reference hashes: {new}")
        references[old, new] = earlier or checksum
    for (old, new), checksum in references.items():
        current = checked_location(old, new)
        check_renamed_file(current, new, checksum)
        if current == old:
            old.rename(new)
    for result in record["results"]:
        if result.get("variants"):
            migrate_method(result, parent, data, scratch)
    if json.dumps(record, sort_keys=True) != original_record:
        atomic_json(checkpoint, record, scratch)


def migrate(data):
    data = data.resolve()
    run_dir = checked_dir(data / "augmentation_runs" / "full-v1")
    lock = run_dir / "active.lock"
    if lock.is_symlink() or not lock.is_file():
        raise ValueError("The vocal run has no lock file. Nothing was renamed.")
    checkpoints = checked_dir(run_dir / "checkpoints")
    output = checked_dir(data / "augmented")
    with exclusive_run(lock):
        keys = source_layout(data, run_dir)
        print(f"Đổi tên dữ liệu vocal đã hoàn tất · 0/{len(keys)} chunk", flush=True)
        for position, key in enumerate(keys, 1):
            migrate_chunk(data, output, checkpoints, run_dir, key)
            if position % 50 == 0 or position == len(keys):
                print(f"Đã kiểm tra tên vocal · {position}/{len(keys)} chunk", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[2] / "data")
    args = parser.parse_args()
    try:
        migrate(args.data)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(status=1, message=f"Lỗi đổi tên vocal: {exc}\n")


if __name__ == "__main__":
    main()

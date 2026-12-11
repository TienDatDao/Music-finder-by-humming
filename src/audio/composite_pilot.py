"""Run a 30-input multi-transform pilot within an explicit 30-song selection."""

import argparse
import csv
import hashlib
import re
import tempfile
import uuid
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from .augmentation_io import (
    MODALITY_SOURCES, load_source, now, read_index, read_wave, sha256, source_path, write_json,
)
from .feature_extractor import TARGET_SR, read_pitch_csv, write_pitch_csv

PILOT_COUNT = 30
ROOT = Path(__file__).resolve().parents[2]


def selected_tracks(list_path, metadata_path, *, expected_count=PILOT_COUNT):
    """Resolve one exact song title or track_id per line."""
    with metadata_path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    ids = {row["track_id"]: row for row in rows}
    titles = {}
    for row in rows:
        titles.setdefault(row["track_name"].strip().casefold(), []).append(row["track_id"])

    selection = {}
    for line in list_path.read_text(encoding="utf-8-sig").splitlines():
        entry = re.sub(r"^(?:[-*]\s+|\d+[.)]\s+)", "", line.strip()).strip().strip("`").strip()
        if not entry or entry.startswith("#"):
            continue
        choices = [entry] if entry in ids else titles.get(entry.casefold(), [])
        if len(choices) != 1:
            raise ValueError(f"Song missing or ambiguous, use its track_id: {entry}")
        track = choices[0]
        if track in selection:
            raise ValueError(f"Duplicate song: {entry}")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", track):
            raise ValueError(f"Invalid track_id: {track}")
        selection[track] = ids[track]["track_name"]
    if expected_count is not None and len(selection) != expected_count:
        raise ValueError(f"Expected {expected_count} distinct songs, received {len(selection)}")
    if not selection:
        raise ValueError("Choose at least one song")
    return selection


def choose_inputs(data, index, selection):
    candidates = []
    for key, row in index.items():
        track = row["track_id"]
        if track not in selection or row["status"] != "ok" or not row.get("midi_median"):
            continue
        if not re.fullmatch(r"[A-Za-z0-9_-]+/chunk_[0-9]+", key):
            raise ValueError(f"Invalid chunk ID in index: {key}")
        for modality, (field, filename) in MODALITY_SOURCES.items():
            source = source_path(data, key, row, field, filename)
            if source.is_file():
                candidates.append((source.relative_to(data).as_posix(), key, modality))
    candidates.sort()
    if len(candidates) < PILOT_COUNT:
        raise ValueError(f"Only {len(candidates)} eligible source files for a 30-file pilot")
    return candidates[:PILOT_COUNT]


def render_candidate(data, stage, index, counters, candidate):
    from .composite_augmentation import CompositeRejected, render_composite

    source_pathname, key, modality = candidate
    track = key.split("/", 1)[0]
    result = {"source_audio": source_pathname, "key": key, "modality": modality}
    try:
        wav, pitch, signal, midi = load_source(data, key, index[key], full=True, modality=modality)
        seed = int.from_bytes(hashlib.sha256(f"combo-v1:{source_pathname}".encode()).digest()[:8], "big")
        pcm, frames, details = render_composite(signal, midi, modality, seed)
        methods = details["methods"]
        if len(methods) < 2 or len({recipe["method"] for recipe in methods}) != len(methods):
            raise ValueError("Expected at least two distinct augmentation methods")

        ordinal = counters[track, modality] + 1
        relative = Path("augmented") / track / modality / f"{modality}_{ordinal:03d}"
        with tempfile.TemporaryDirectory(dir=stage, prefix=".candidate-") as tmp:
            temp = Path(tmp)
            wave = temp / "candidate.wav"
            csv_path = temp / "candidate.csv"
            sf.write(wave, pcm, TARGET_SR, subtype="PCM_16")
            decoded = read_wave(wave)
            if not np.array_equal(np.rint(decoded * 32768).astype(np.int16), pcm):
                raise ValueError("WAV differs from the signal used for pitch measurement")
            write_pitch_csv(csv_path, frames)
            measured = read_pitch_csv(csv_path, details["valid_samples"])
            if not np.any(np.isfinite(measured)):
                raise ValueError("Output pitch contains no voiced frames")
            audio_hash, pitch_hash = sha256(wave), sha256(csv_path)
            wave_out, pitch_out = (stage / relative.with_suffix(ext) for ext in (".wav", ".csv"))
            wave_out.parent.mkdir(parents=True, exist_ok=True)
            wave.rename(wave_out)
            csv_path.rename(pitch_out)
        counters[track, modality] = ordinal
        return {
            **result, **details, "status": "created",
            "source_audio_sha256": sha256(wav), "source_pitch_sha256": sha256(pitch),
            "source_pitch": pitch.relative_to(data).as_posix(),
            "audio_path": relative.with_suffix(".wav").as_posix(), "audio_sha256": audio_hash,
            "pitch_path": relative.with_suffix(".csv").as_posix(), "pitch_sha256": pitch_hash,
        }
    except CompositeRejected as exc:
        return {**result, "status": "rejected", "reason": str(exc), "rejections": exc.rejections}
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        return {**result, "status": "error", "reason": str(exc)}


def pilot_report(manifest, destination):
    results = manifest["results"]
    created = [row for row in results if row["status"] == "created"]
    methods = Counter(recipe["method"] for row in created for recipe in row["methods"])
    modality = Counter(row["modality"] for row in created)
    lines = [
        "# Báo cáo thử nghiệm augmentation kết hợp", "",
        f"Đã thử **{len(results)} file nguồn** và tạo **{len(created)} cặp WAV/CSV**.",
        "Đầu vào được sắp theo đường dẫn tương đối của các file có pitch trong danh sách bài được chọn.",
        "", "| Nhóm | WAV | CSV |", "|---|---:|---:|",
    ]
    lines += [f"| {name} | {modality[name]} | {modality[name]} |" for name in MODALITY_SOURCES]
    lines += ["", "## Phương pháp đã áp dụng", ""]
    lines += [f"- `{name}` xuất hiện trong {count} mẫu." for name, count in methods.most_common()]
    failed = [row for row in results if row["status"] != "created"]
    if failed:
        lines += ["", "## Mẫu chưa đạt", ""]
        lines += [f"- `{row['source_audio']}` · {row['reason']}" for row in failed]
    lines += [
        "", "Đầu ra giữ nguyên tên nhóm `audio`, `vocal`, `melody` và đánh số trong từng bài.",
        "Các mẫu đã lưu có WAV/CSV đã đọc lại và ít nhất hai phép biến đổi khác nhau.",
        "Chi tiết QC, thứ tự và tham số nằm trong [manifest.json](manifest.json).",
        "Lượt chạy kết thúc sau phạm vi thử nghiệm 30 file.", "",
    ]
    destination.write_text("\n".join(lines), encoding="utf-8")


def run(data, index, selection, candidates):
    from .fast_viterbi import enable_for_worker

    enable_for_worker()
    output = data / "augmentation_runs" / "composite-pilot"
    if output.resolve() != output:
        raise ValueError("Pilot directory is redirected")
    output.mkdir(parents=True, exist_ok=True)
    run_name = f"pilot-{uuid.uuid4().hex}"
    final = output / run_name
    counters = Counter()
    hashes = set()
    results = []
    with tempfile.TemporaryDirectory(dir=output, prefix=".pilot-") as tmp:
        stage = Path(tmp) / run_name
        stage.mkdir()
        for track in {key.split("/", 1)[0] for _, key, _ in candidates}:
            for modality in MODALITY_SOURCES:
                (stage / "augmented" / track / modality).mkdir(parents=True, exist_ok=True)
        for i, candidate in enumerate(candidates, 1):
            result = render_candidate(data, stage, index, counters, candidate)
            if result["status"] == "created":
                if result["audio_sha256"] in hashes:
                    for field in ("audio_path", "pitch_path"):
                        (stage / result.pop(field)).unlink()
                    counters[result["key"].split("/", 1)[0], result["modality"]] -= 1
                    result.update(status="rejected", reason="Duplicate WAV checksum across pilot")
                else:
                    hashes.add(result["audio_sha256"])
            results.append(result)
            print(f"[{i}/{PILOT_COUNT}] {candidate[0]} · {result['status']}", flush=True)
        manifest = {"created_at": now(), "selected_songs": selection, "results": results}
        write_json(stage / "manifest.json", manifest)
        pilot_report(manifest, stage / "report.md")
        stage.rename(final)
    return final, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--songs-file", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    data = ROOT / "data"
    try:
        selection = selected_tracks(args.songs_file, data / "metadata.csv")
        index = read_index(data)
        candidates = choose_inputs(data, index, selection)
        if args.dry_run:
            for i, (source, _, modality) in enumerate(candidates, 1):
                print(f"{i:02d} {modality} {source}")
            return 0
        final, results = run(data, index, selection, candidates)
        print(f"Pilot report: {final / 'report.md'}")
        return int(any(row["status"] != "created" for row in results))
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())

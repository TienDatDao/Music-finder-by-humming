"""Complete and resume the composite dataset for the selected training songs."""

import argparse
import hashlib
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import count
from pathlib import Path

import numpy as np

from .augmentation_full import exclusive_run
from .augmentation_io import read_index
from .composite_augmentation import CompositeRejected, render_composite
from .composite_pilot import ROOT, selected_tracks
from .composite_report import dataset_stats, write_report
from .composite_sources import choose_source
from .composite_store import ERRORS, JOB, QUOTAS, GroupStore, export_pair, plain_path
from .fast_viterbi import enable_for_worker

WORKERS = min(4, os.cpu_count() or 1)


def seed_for(track, modality, request):
    key = f"{JOB}:{track}:{modality}:{request}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def prepare_sources(data, track, modality, rows, receipt):
    sources = []
    failures = []
    for key, row in rows:
        try:
            sources.append(choose_source(data, key, row, modality))
        except ERRORS as exc:
            failures.append({"source": key, "reason": str(exc)})
    receipt["source_rejections"] = failures
    rng = np.random.default_rng(seed_for(track, modality, 0))
    return [sources[i] for i in rng.permutation(len(sources))]


def try_candidate(data, store, sources, phase):
    receipt = store.receipt
    receipt["request_cursor"] += 1
    request = receipt["request_cursor"]
    modality = receipt["modality"]
    seed = seed_for(receipt["track"], modality, request)
    source, gate = sources[(request - 1) % len(sources)]
    try:
        pcm, frames, details = render_composite(
            source.signal, source.midi, modality, seed,
            attempts=2, conservative=phase != "standard", rescue=phase == "rescue", gate_melody=gate,
        )
    except CompositeRejected as exc:
        store.reject(exc.rejections)
        return
    except (RuntimeError, ValueError) as exc:
        store.reject([{"reason": str(exc)}])
        return

    store.reject(details.pop("rejections"))
    try:
        hashes = export_pair(store.work, pcm, frames, details["valid_samples"])
    except ValueError as exc:
        store.reject([{"reason": str(exc)}])
        return
    if hashes["audio_sha256"] in store.hashes:
        store.reject([{"reason": "duplicate_wav"}])
        return
    store.publish({
        **details, **hashes,
        "request": request, "selection_phase": phase, "source": source.key,
        "source_audio": source.wave.relative_to(data.parent).as_posix(),
        "source_pitch": source.pitch.relative_to(data.parent).as_posix(),
        "fallback": source.fallback,
    })


def fill_group(data, store, track, title, modality, rows):
    quota = QUOTAS[modality]
    status = f"{title} · {modality}"
    if not store.remaining:
        print(f"{status} · đã đủ {quota}/{quota}", flush=True)
        return
    print(f"{status} · kiểm tra nguồn · còn thiếu {store.remaining}/{quota}", flush=True)
    sources = prepare_sources(data, track, modality, rows, store.receipt)
    if not sources:
        store.save()
        raise ValueError("Không tìm được nguồn đạt kiểm tra của bài")
    stages = (
        ("standard", "tạo mẫu"),
        ("conservative", "bù bằng biến đổi nhẹ"),
        ("rescue", "bù bằng lưới tham số mở rộng"),
    )
    try:
        for phase, label in stages:
            if not store.remaining:
                break
            if phase == "standard":
                budget = max(0, quota - store.receipt["request_cursor"])
            elif phase == "conservative":
                budget = max(3 * store.remaining, 2 * len(sources))
            else:
                budget = max(8 * store.remaining, 4 * len(sources))
            if not budget:
                continue
            print(f"{status} · {label} · đã có {quota - store.remaining}/{quota}", flush=True)
            last_success = 0
            attempts = count(1) if phase == "rescue" else range(1, budget + 1)
            for attempt in attempts:
                before = store.remaining
                try_candidate(data, store, sources, phase)
                if store.remaining < before:
                    last_success = attempt
                if not store.remaining:
                    break
                if phase == "rescue" and attempt - last_success >= budget:
                    break
                if attempt % 25 == 0:
                    store.save()
                    print(f"{status} · {label} · đã có {quota - store.remaining}/{quota}", flush=True)
    finally:
        if not store.pending.exists():
            store.save()

    print(f"{status} · đã lưu {quota - store.remaining}/{quota}", flush=True)
    if store.remaining:
        raise ValueError(f"Còn thiếu {store.remaining} mẫu sau các lượt bù")


def run_song(data, run_dir, track, title, rows):
    parent = plain_path(data / "augmented" / track)
    parent.mkdir(exist_ok=True)
    unexpected = {item.name for item in parent.iterdir()} - QUOTAS.keys()
    if unexpected:
        raise ValueError(f"Tệp hoặc thư mục ngoài cấu trúc yêu cầu: {', '.join(sorted(unexpected))}")
    errors = []
    for modality in QUOTAS:
        try:
            work = plain_path(run_dir / "resume" / track / modality)
            work.mkdir(parents=True, exist_ok=True)
            with exclusive_run(plain_path(work / "active.lock")):
                store = GroupStore(parent / modality, work, track, modality)
                fill_group(data, store, track, title, modality, rows)
        except ERRORS as exc:
            message = f"{title} · {modality} · {exc}"
            errors.append(message)
            print(message, flush=True)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=WORKERS)
    parser.add_argument("--songs-file", type=Path, default=ROOT / "configs/humming_test_tracks.txt")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    data = ROOT / "data"
    selection = selected_tracks(args.songs_file, data / "metadata.csv", expected_count=None)
    total = len(selection) * sum(QUOTAS.values())
    output = plain_path(data / "augmented")
    run_dir = plain_path(data / "augmentation_runs" / JOB)
    output.mkdir(exist_ok=True)
    unexpected = {path.name for path in output.iterdir() if path.is_dir()} - selection.keys()
    if unexpected:
        parser.error(f"Unexpected track folders in {output}: {', '.join(sorted(unexpected))}")
    run_dir.mkdir(parents=True, exist_ok=True)
    errors = []
    with exclusive_run(plain_path(run_dir / "active.lock")):
        if not args.report_only:
            song_rows = {track: [] for track in selection}
            for key, row in read_index(data).items():
                track = row["track_id"]
                if track in song_rows and row["status"] == "ok" and row.get("midi_median"):
                    song_rows[track].append((key, row))

            print(f"Bắt đầu · {len(selection)} bài · 167 audio + 167 vocal + 166 melody mỗi bài", flush=True)
            started = time.monotonic()
            with ProcessPoolExecutor(
                max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                initializer=enable_for_worker,
            ) as pool:
                jobs = {
                    pool.submit(run_song, data, run_dir, track, selection[track], rows): track
                    for track, rows in song_rows.items()
                }
                for i, job in enumerate(as_completed(jobs), 1):
                    try:
                        errors.extend(job.result())
                    except ERRORS as exc:
                        message = f"{selection[jobs[job]]} · {exc}"
                        errors.append(message)
                        print(message, flush=True)
                    elapsed = (time.monotonic() - started) / 60
                    print(f"Đã xử lý {i}/{len(selection)} bài · {elapsed:.1f} phút", flush=True)

        stats = dataset_stats(output, selection)
        out = write_report(run_dir / "report.md", selection, stats, errors)
        complete = stats.accepted == total and not (errors or stats.issues)
        label = "Đủ quota" if complete else "Còn thiếu hoặc có lỗi kiểm tra"
        print(f"{label} · {stats.accepted}/{total} cặp · loại {stats.rejected} · {out}", flush=True)
    return 0 if args.report_only or complete else 1


if __name__ == "__main__":
    raise SystemExit(main())

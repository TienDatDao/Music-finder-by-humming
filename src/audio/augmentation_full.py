"""Resumable corpus augmentation with live terminal progress."""

import csv
import json
import multiprocessing
import os
import shutil
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from queue import Empty

from .augmentation_batch import PILOT_ERRORS, run_chunk
from .augmentation_io import digest, now, sha256, write_json

WORKER_EVENTS = None
VERSION = "full-v1"


@contextmanager
def exclusive_run(path):
    with path.open("a+b", buffering=0) as handle:
        if not handle.tell():
            handle.write(b"\0")
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Đã có một lượt augmentation toàn bộ đang chạy.") from exc
        yield


def initialize_worker(events):
    global WORKER_EVENTS
    WORKER_EVENTS = events
    from .fast_viterbi import enable_for_worker

    enable_for_worker()


def process_full_chunk(data, output, key, row, config, env, modality):
    def progress(stage):
        WORKER_EVENTS.put((key, stage))

    return run_chunk(data, output, key, row, config, env, full=True, progress=progress, modality=modality)


def save_checkpoint(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        source = Path(tmp) / path.name
        write_json(source, result)
        source.rename(path)


def expected_paths_present(data, record):
    for result in record["results"]:
        source = result.get("identity", result)
        for field in ("reference_audio", "reference_pitch"):
            if field in source and not (data / source[field]).is_file():
                return False
        for variant in result.get("variants", []):
            if not all((data / variant[field]).is_file() for field in ("audio_path", "pitch_path")):
                return False
    return True


class Progress:
    def __init__(self, index, names, log):
        self.names = names
        self.log = log
        self.tracks = Counter(row["track_id"] for row in index.values())
        self.ranks = {track: i for i, track in enumerate(self.tracks, 1)}
        self.total = len(index)
        self.done = Counter()
        self.stats = Counter()

    def message(self, message):
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        self.log.write(line + "\n")
        self.log.flush()

    def stage(self, key, stage):
        track, chunk = key.split("/")
        title = self.names.get(track, track)
        self.message(f"Bài {self.ranks[track]}/{len(self.tracks)} {title} · {chunk} · {stage}")

    def completed(self, key, record):
        track = key.split("/")[0]
        self.done[track] += 1
        self.stats["chunks"] += 1
        if self.done[track] == self.tracks[track]:
            self.stats["songs"] += 1
        for result in record["results"]:
            self.stats[result["status"]] += 1
            self.stats["samples"] += len(result.get("variants", []))
            self.stats["rejected_candidates"] += len(result.get("rejections", []))
            if result["status"] in {"failed", "rejected", "skipped"} and result.get("reason"):
                label = result.get("method", "nguồn")
                self.stage(key, f"{label} · {result['status']} · {result['reason']}")

    def totals(self, key):
        return (
            f"Đã duyệt {self.stats['songs']}/{len(self.tracks)} bài · "
            f"{self.stats['chunks']}/{self.total} chunk · {self.stats['samples']} cặp lưu · "
            f"{self.stats['rejected_candidates']} ứng viên loại · "
            f"{self.stats['skipped']} chunk bỏ qua · "
            f"{self.stats['partial'] + self.stats['rejected'] + self.stats['failed']} mục thiếu/lỗi · {key}"
        )


def run_full(data, index, config, workers, *, modality="vocal"):
    run_version = VERSION if modality == "vocal" else f"{VERSION}-{modality}"
    output, run_dir = data / "augmented", data / "augmentation_runs" / run_version
    if output.resolve() != output or run_dir.resolve() != run_dir:
        raise ValueError("Đường dẫn đầu ra đã bị chuyển hướng.")
    if not index:
        raise ValueError("Chỉ mục chunk rỗng.")
    run_dir.mkdir(parents=True, exist_ok=True)
    names = {}
    metadata = data / "metadata.csv"
    if metadata.exists():
        with metadata.open(newline="", encoding="utf-8-sig") as handle:
            names = {row["track_id"]: row["track_name"] for row in csv.DictReader(handle)}

    with exclusive_run(run_dir / "active.lock"), (run_dir / "progress.log").open(
        "a", encoding="utf-8",
    ) as log:
        progress = Progress(index, names, log)
        env = {name: version(name) for name in ("librosa", "numpy", "scipy", "soundfile", "soxr")}
        signature = digest([config, env, sha256(data / "processed" / "chunks_index.csv")])
        identity = {"signature": signature, "version": run_version, "config": config, "dependencies": env}
        session = run_dir / "session.json"
        if session.exists():
            if json.loads(session.read_text(encoding="utf-8")) != identity:
                raise ValueError("Checkpoint thuộc bộ cấu hình, chỉ mục hoặc phiên bản thư viện khác.")
        else:
            if modality == "vocal" and output.exists() and any(output.iterdir()):
                raise ValueError("data/augmented đang chứa lượt trước. Hãy lưu trữ lượt đó trước.")
            save_checkpoint(session, identity)

        progress.message(
            f"Bắt đầu/tiếp tục {modality} · {len(progress.tracks)} bài · {len(index)} chunk trong chỉ mục · "
            f"{len(config['methods'])} phương pháp × {config['variants_per_method']} mẫu · {workers} worker."
        )
        progress.message(f"Dung lượng trống {shutil.disk_usage(data).free / 1e9:.1f} GB · log {run_dir / 'progress.log'}")
        pending = {}
        checkpoints = run_dir / "checkpoints"
        for key, row in index.items():
            checkpoint = checkpoints / f"{key}.json"
            if checkpoint.is_file():
                record = json.loads(checkpoint.read_text(encoding="utf-8"))
                if not expected_paths_present(data, record):
                    raise RuntimeError(f"Thiếu đầu ra đã xác nhận cho {key}. Giữ checkpoint để tránh ghi đè.")
                progress.completed(key, record)
            else:
                pending[key] = row
        progress.message(progress.totals(f"Còn {len(pending)} chunk trong hàng đợi"))

        if pending:
            context = multiprocessing.get_context("spawn")
            events = context.Queue()
            with ProcessPoolExecutor(
                max_workers=min(workers, len(pending)), mp_context=context,
                initializer=initialize_worker, initargs=(events,),
            ) as pool:
                jobs = {
                    pool.submit(process_full_chunk, data, output, key, row, config, env, modality): key
                    for key, row in pending.items()
                }
                try:
                    while jobs:
                        try:
                            key, stage = events.get(timeout=0.25)
                            progress.stage(key, stage)
                        except Empty:
                            pass
                        for job in [item for item in jobs if item.done()]:
                            key = jobs.pop(job)
                            results = job.result()
                            record = {"key": key, "finished_at": now(), "results": results}
                            save_checkpoint(checkpoints / f"{key}.json", record)
                            progress.completed(key, record)
                            progress.message(progress.totals(key))
                    while True:
                        try:
                            progress.stage(*events.get_nowait())
                        except Empty:
                            break
                except (KeyboardInterrupt, *PILOT_ERRORS):
                    for job in jobs:
                        job.cancel()
                    raise
            events.close()

        summary = run_dir / f"summary-{time.time_ns()}.json"
        save_checkpoint(summary, {
            "version": run_version, "completed_at": now(), "stats": dict(progress.stats),
            "songs_in_index": len(progress.tracks), "chunks_in_index": progress.total,
            "checkpoints": checkpoints.relative_to(data).as_posix(),
        })
        progress.message(progress.totals(f"Hoàn tất lượt duyệt · {summary}"))
        return 0

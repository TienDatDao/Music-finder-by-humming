"""Wait for vocal augmentation, then run audio and melody sequentially."""

import argparse
import csv
import ctypes
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN_NAMES = {"vocal": "full-v1", "audio": "full-v1-audio", "melody": "full-v1-melody"}
FOLLOWUP_NAME = "followup-v1"
REPORT_NAME = "augmentation_report.md"
VIETNAM_TIME = timezone(timedelta(hours=7))
PAIR_BYTES = 384 * 1024
PER_CHUNK_METADATA_BYTES = 128 * 1024
DISK_RESERVE = 1024 ** 3


def load_corpus(root):
    path = root / "data" / "processed" / "chunks_index.csv"
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Chỉ mục chunk rỗng.")
    keys = {(row["track_id"], row["chunk_id"]) for row in rows}
    if len(keys) != len(rows):
        raise ValueError("Chỉ mục có chunk trùng khóa.")
    return rows, (len({track for track, _ in keys}), len(keys))


def stage_dir(root, modality):
    return root / "data" / "augmentation_runs" / RUN_NAMES[modality]


def completed_summary(directory, expected):
    songs, chunks = expected
    for file in sorted(directory.glob("summary-*.json"), reverse=True):
        try:
            summary = json.loads(file.read_text(encoding="utf-8"))
            stats = summary["stats"]
            counts = (
                summary["songs_in_index"], summary["chunks_in_index"],
                stats["songs"], stats["chunks"],
            )
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if counts == (songs, chunks, songs, chunks):
            return file, summary
    return None


def process_alive(pid):
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    # Unlike os.kill on Windows, these APIs only examine the process handle.
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
    kernel.WaitForSingleObject.restype = ctypes.c_uint32
    kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
    kernel.CloseHandle.restype = ctypes.c_int
    handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if not handle:
        return ctypes.get_last_error() != 87  # ERROR_INVALID_PARAMETER (PID no longer exists)
    try:
        return kernel.WaitForSingleObject(handle, 0) != 0  # WAIT_OBJECT_0 means it exited
    finally:
        kernel.CloseHandle(handle)


def try_lock(handle):
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


@contextmanager
def exclusive_run(path):
    with path.open("a+b", buffering=0) as handle:
        if not handle.tell():
            handle.write(b"\0")
        handle.seek(0)
        try:
            try_lock(handle)
        except OSError as exc:
            raise RuntimeError("Đã có một tiến trình điều phối đang chạy.") from exc
        yield


def stage_running(directory):
    """Try an existing lock without writing or stopping the stage process."""
    try:
        with (directory / "active.lock").open("r+b") as handle:
            try_lock(handle)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return False


@contextmanager
def keep_awake(log):
    if os.name != "nt":
        yield
        return
    call = ctypes.WinDLL("kernel32", use_last_error=True).SetThreadExecutionState
    call.argtypes = (ctypes.c_uint32,)
    call.restype = ctypes.c_uint32
    continuous, system_required = 0x80000000, 0x00000001
    previous = call(continuous | system_required)
    if previous:
        log("Đã yêu cầu Windows giữ máy thức trong khi chạy. Màn hình vẫn có thể tắt.")
    else:
        log("Windows không nhận yêu cầu giữ máy thức. Tiến độ được lưu nếu máy ngủ.")
    try:
        yield
    finally:
        if previous:
            call(continuous)


def recent_progress(directory):
    try:
        with (directory / "progress.log").open("rb") as handle:
            end = handle.seek(0, os.SEEK_END)
            handle.seek(max(end - 32768, 0))
            lines = handle.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return next((line for line in reversed(lines) if "Đã duyệt" in line), "")


def wait_for_vocal(root, expected, pid, poll, log):
    directory = stage_dir(root, "vocal")
    stopped_since = None
    last_progress = ""
    while True:
        result = completed_summary(directory, expected)
        running = stage_running(directory)
        if result and not running:
            return result
        if not result and pid and not running and not process_alive(pid):
            stopped_since = stopped_since or time.monotonic()
            if time.monotonic() - stopped_since >= 60:
                raise RuntimeError("Tiến trình vocal đã thoát nhưng chưa có bản tổng kết đủ số chunk.")
        else:
            stopped_since = None
        latest = recent_progress(directory)
        if latest and latest != last_progress:
            log(f"Đang chờ vocal · {latest}")
            last_progress = latest
        time.sleep(poll)


def bytes_needed(rows, directory, variants):
    estimate = DISK_RESERVE
    for row in rows:
        if row["status"] != "ok":
            continue
        key = f"{row['track_id']}/{row['chunk_id']}"
        if (directory / "checkpoints" / f"{key}.json").is_file():
            continue
        estimate += PAIR_BYTES + PER_CHUNK_METADATA_BYTES
        if row.get("midi_median", "unknown"):
            estimate += PAIR_BYTES * variants
    return estimate


def run_child(root, module, arguments, log):
    env = os.environ.copy()
    env.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "qbh-pilot-numba"))
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("NUMBA_NUM_THREADS", "1")
    env.setdefault("PYTHONUTF8", "1")
    command = [sys.executable, "-B", "-u", "-m", module, *arguments]
    log("Khởi chạy " + " ".join(command[3:]))
    subprocess.run(command, cwd=root, env=env, check=True)


def run_stage(root, modality, rows, expected, variants, workers, poll, log):
    directory = stage_dir(root, modality)
    if stage_running(directory):
        log(f"Tiếp tục đợi lượt {modality} đã chạy.")
        while stage_running(directory):
            time.sleep(poll)
    previous = completed_summary(directory, expected)
    if previous:
        log(f"Đã có bản tổng kết {modality} · {previous[0].name}")
        return previous
    free = shutil.disk_usage(root).free
    estimate = bytes_needed(rows, directory, variants)
    log(f"Kiểm tra dung lượng {modality} · trống {free / 1e9:.1f} GB · dự trù {estimate / 1e9:.1f} GB")
    if free < estimate:
        raise RuntimeError(
            f"Chưa đủ dung lượng cho {modality}. Ổ đĩa còn {free / 1e9:.1f} GB, "
            f"cần dự trù {estimate / 1e9:.1f} GB cho phần còn lại."
        )
    run_child(root, "src.audio.augment", ["--all", "--modality", modality, "--workers", str(workers)], log)
    result = completed_summary(directory, expected)
    if not result:
        raise RuntimeError(f"Lượt {modality} thoát mà chưa có bản tổng kết đủ số chunk.")
    log(f"Đã duyệt xong {modality} · {result[0].name}")
    return result


def checkpoint_rollup(directory):
    methods = defaultdict(Counter)
    totals, reasons = Counter(), Counter()
    for file in (directory / "checkpoints").glob("*/*.json"):
        try:
            results = json.loads(file.read_text(encoding="utf-8"))["results"]
        except (OSError, ValueError, KeyError, TypeError):
            totals["unreadable"] += 1
            continue
        totals["chunks"] += 1
        for result in results:
            state = result["status"]
            samples = len(result.get("variants", []))
            totals[state] += 1
            totals["samples"] += samples
            if result.get("method"):
                methods[result["method"]][state] += 1
                methods[result["method"]]["samples"] += samples
            if state in {"skipped", "failed", "rejected"} and result.get("reason"):
                reasons[result["reason"].splitlines()[0]] += 1
    return totals, methods, reasons


def write_report(root, expected, config, summaries, status):
    songs, chunks = expected
    work = config["methods"]
    target = config["variants_per_method"]
    date = datetime.now(VIETNAM_TIME).strftime("%d/%m/%Y %H:%M")
    lines = [
        "# Báo cáo tăng cường dữ liệu âm thanh", "",
        f"Cập nhật lúc {date} (UTC+7). {status}", "",
        f"Phạm vi gồm **{songs} bài**, **{chunks} chunk**. Mỗi loại dùng {len(work)} phương pháp "
        f"và đặt mục tiêu {target} cặp WAV/CSV cho mỗi phương pháp trên từng chunk đạt kiểm tra.",
        "", "## Kết quả theo loại dữ liệu", "",
        "| Loại | Trạng thái | Bài đã duyệt | Chunk đã duyệt | Cặp WAV/CSV lưu | Chunk bỏ qua | "
        "Nhóm thiếu mẫu | Nhóm bị loại | Nhóm lỗi |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rollups = {}
    for modality in RUN_NAMES:
        directory = stage_dir(root, modality)
        totals, methods, reasons = checkpoint_rollup(directory)
        rollups[modality] = (totals, methods, reasons)
        completed = summaries.get(modality)
        stats = completed[1]["stats"] if completed else totals
        state = "Đã duyệt xong" if completed else ("Chưa hoàn tất" if totals["chunks"] else "Chưa chạy")
        fields = [stats.get(key, 0) for key in ("chunks", "samples", "skipped", "partial", "rejected", "failed")]
        lines.append("| " + " | ".join(map(str, [modality, state, stats.get("songs", "—"), *fields])) + " |")

    lines += [
        "", "## Tên và nội dung tệp", "",
        "Trong `data/augmented/<track_id>/<chunk_id>/`, tiền tố `vocal_`, `audio_` và "
        "`melody_` cho biết nguồn của mẫu. WAV và CSV tương ứng dùng cùng tên cơ sở. "
        "Ví dụ, `audio_sample_01.wav` đi cùng `audio_sample_01.csv` trong nhóm `audio_pitch_shift`.", "",
        "- `vocal` dùng giọng hát tách riêng. CSV lưu cao độ đọc từ giọng hát đã biến đổi.",
        "- `audio` dùng bản phối đầy đủ. CSV dùng cao độ tham chiếu từ giọng hát được biến đổi "
        "đồng bộ bằng cùng tham số, seed và phép đổi trục thời gian. CSV từ lượt vocal được dùng "
        "lại nếu tham số và checksum khớp.",
        "- `melody` dùng giai điệu tổng hợp. CSV lưu cao độ đo trên chính WAV đó bằng pYIN.", "",
        "## Kết quả theo phương pháp", "",
        "| Phương pháp | Vocal | Audio | Melody |", "|---|---:|---:|---:|",
    ]
    for method in work:
        values = [rollups[modality][1].get(method, Counter())["samples"] for modality in RUN_NAMES]
        lines.append(f"| `{method}` | {values[0]} | {values[1]} | {values[2]} |")
    lines += ["", "## Kiểm tra và truy vết", ""]
    for modality, (totals, _, reasons) in rollups.items():
        directory = stage_dir(root, modality)
        if modality in summaries:
            summary_file = summaries[modality][0].relative_to(root).as_posix()
            details = f"[Bản tổng kết]({summary_file})"
        elif directory.exists():
            detail_path = (directory / "progress.log").relative_to(root).as_posix()
            details = f"[Log tiến độ]({detail_path})"
        else:
            details = "Chưa có dữ liệu."
        lines.append(f"- **{modality}**. {details}")
        if totals["unreadable"]:
            lines.append(f"  Có {totals['unreadable']} checkpoint đọc lỗi khi tổng hợp.")
        for reason, count in reasons.most_common(5):
            safe_reason = reason.replace("|", "\\|").replace("\r", " ")
            lines.append(f"  - {count} lần · {safe_reason}")
    lines += [
        "", "Các nhóm thiếu mẫu giữ số cặp đã đạt kiểm tra. Mục bị bỏ qua, bị loại hoặc lỗi phản ánh "
        "trạng thái của lần chạy và được ghi kèm lý do trong checkpoint.",
        "", f"[Log điều phối](data/augmentation_runs/{FOLLOWUP_NAME}/progress.log)", "",
    ]

    destination = root / REPORT_NAME
    with tempfile.TemporaryDirectory(prefix=".augmentation-report-", dir=root) as tmp:
        staged = Path(tmp) / REPORT_NAME
        staged.write_text("\n".join(lines), encoding="utf-8")
        staged.replace(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=8)
    parser.add_argument("--vocal-pid", type=int)
    parser.add_argument("--poll", type=int, choices=range(1, 301), default=15)
    parser.add_argument("--dry-run", action="store_true", help="Chỉ kiểm tra chế độ chờ và dung lượng.")
    args = parser.parse_args()
    if args.vocal_pid is not None and args.vocal_pid <= 0:
        parser.error("--vocal-pid phải là số PID dương.")
    rows, expected = load_corpus(ROOT)
    config = json.loads((ROOT / "configs" / "augmentation_full.json").read_text(encoding="utf-8"))
    variants = len(config["methods"]) * config["variants_per_method"]
    vocal_dir = stage_dir(ROOT, "vocal")
    if args.dry_run:
        status = "đã duyệt xong" if completed_summary(vocal_dir, expected) else "đang chờ hoàn tất"
        print(f"Vocal {status} · {expected[0]} bài · {expected[1]} chunk")
        estimate = bytes_needed(rows, stage_dir(ROOT, "audio"), variants)
        print(f"Dự trù cho lượt audio · {estimate / 1e9:.1f} GB")
        return 0

    location = ROOT / "data" / "augmentation_runs" / FOLLOWUP_NAME
    if location.resolve() != location:
        parser.error("Đường dẫn log điều phối đã bị chuyển hướng.")
    location.mkdir(parents=True, exist_ok=True)
    with exclusive_run(location / "active.lock"), (location / "progress.log").open("a", encoding="utf-8") as stream:
        def log(message):
            now = datetime.now(VIETNAM_TIME).strftime("%H:%M:%S")
            line = f"[{now}] {message}"
            print(line, flush=True)
            stream.write(line + "\n")
            stream.flush()

        summaries = {}
        try:
            with keep_awake(log):
                log("Điều phối đang theo dõi lượt vocal trước khi bắt đầu audio và melody.")
                summaries["vocal"] = wait_for_vocal(ROOT, expected, args.vocal_pid, args.poll, log)
                log("Vocal đã duyệt đủ chỉ mục.")
                run_child(ROOT, "src.audio.augmentation_vocal_names", [], log)
                for modality in ("audio", "melody"):
                    summaries[modality] = run_stage(
                        ROOT, modality, rows, expected, variants, args.workers, args.poll, log,
                    )
                report = write_report(ROOT, expected, config, summaries, "Cả ba lượt đã duyệt xong.")
                log(f"Báo cáo đã được ghi · {report}")
        except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
            log(f"Lượt điều phối dừng do lỗi · {exc}")
            report = write_report(ROOT, expected, config, summaries, f"Lượt điều phối dừng · {exc}")
            log(f"Báo cáo đã được ghi · {report}")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

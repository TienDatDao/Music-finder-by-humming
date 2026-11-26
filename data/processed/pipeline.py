"""CLI and orchestration for corpus preprocessing."""

import argparse
import csv
import os
import shutil
import sys
import time
from collections import Counter, OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed

from .catalog import INDEX_FIELDS, write_indexes
from .chunk_processing import process_chunk
from .separation import cache_complete, load_demucs, separate_track
from .settings import CACHE_DIR, CHUNKS_DIR, CHUNKS_INDEX_CSV, DEFAULT_MODEL, METADATA_CSV, TRACKS_INDEX_CSV


def fmt_time(sec):
    sec = int(max(0, sec))
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m:02d}m{s:02d}s"


def main():
    parser = argparse.ArgumentParser(description="Tiền xử lý dữ liệu nhạc đầy đủ.")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                        help="số tiến trình cho bước làm sạch/pitch")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="model Demucs")
    parser.add_argument("--limit-tracks", type=int, default=0,
                        help="chỉ xử lý N bài đầu tiên (để chạy thử)")
    parser.add_argument("--keep-cache", action="store_true",
                        help="giữ lại cache vocals sau khi xong")
    parser.add_argument("--no-separation", action="store_true",
                        help="CHỈ ĐỂ THỬ NGHIỆM: bỏ tách giọng, dùng bản mix làm vocals")
    args = parser.parse_args()

    if not CHUNKS_DIR.exists():
        sys.exit(f"Không tìm thấy thư mục: {CHUNKS_DIR}")

    tracks = OrderedDict()
    for track_dir in sorted(p for p in CHUNKS_DIR.iterdir() if p.is_dir()):
        files = sorted(track_dir.glob("chunk_*.wav"))
        if files:
            tracks[track_dir.name] = files
    if args.limit_tracks > 0:
        tracks = OrderedDict(list(tracks.items())[: args.limit_tracks])
    if not tracks:
        sys.exit("Không có chunk nào để xử lý.")

    n_tracks = len(tracks)
    n_chunks = sum(len(v) for v in tracks.values())
    print(f"Tìm thấy {n_tracks} bài hát, {n_chunks} chunk.")

    if METADATA_CSV.exists():
        with open(METADATA_CSV, newline="", encoding="utf-8-sig") as f:
            meta_ids = {row.get("track_id") for row in csv.DictReader(f)}
        missing = [t for t in tracks if t not in meta_ids]
        if missing:
            print(f"[Cảnh báo] {len(missing)} thư mục không khớp track_id trong "
                  f"metadata.csv (ví dụ: {missing[:3]})")

    # ===== Bước A: tách giọng hát (tuần tự) =====
    print("\n===== BƯỚC 1/2: TÁCH GIỌNG HÁT =====")
    todo = [t for t, files in tracks.items() if not cache_complete(t, files)]
    print(f"{n_tracks - len(todo)} bài đã có cache, cần tách {len(todo)} bài.")
    sep_mode, sep_error = {}, {}

    if todo:
        model, device = (None, "cpu") if args.no_separation else load_demucs(args.model, args.device)
        t0 = time.time()
        done = 0
        for t in todo:
            idx = list(tracks).index(t) + 1
            files = tracks[t]
            print(f"[Tách giọng | bài {idx}/{n_tracks} | xong {done}/{len(todo)}] "
                  f"đang xử lý {t} ({len(files)} chunk)...", flush=True)
            t1 = time.time()
            try:
                sep_mode[t] = separate_track(model, device, t, files)
                print(f"    -> xong ({sep_mode[t]}) trong {fmt_time(time.time() - t1)}",
                      flush=True)
            except Exception as exc:
                sep_error[t] = f"{type(exc).__name__}: {exc}"
                print(f"    -> LỖI: {sep_error[t]}", flush=True)
            done += 1
            eta = (time.time() - t0) / done * (len(todo) - done)
            print(f"    Tiến độ tách giọng: {done}/{len(todo)} bài "
                  f"({done / len(todo) * 100:.1f}%) | đã chạy {fmt_time(time.time() - t0)} "
                  f"| còn khoảng {fmt_time(eta)}", flush=True)
        if model is not None:
            del model
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
    for t in tracks:
        sep_mode.setdefault(t, "cache")

    # ===== Bước B: làm sạch + pitch + melody + mel (song song) =====
    print("\n===== BƯỚC 2/2: LÀM SẠCH, PITCH (40 ms / 10 ms), MELODY, MEL =====")
    tasks = [(wav, t, wav.stem) for t, files in tracks.items() for wav in files]
    print(f"{len(tasks)} chunk, {args.workers} tiến trình.", flush=True)

    results = []
    ok = rejected = 0
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_chunk, task): task for task in tasks}
        for i, fut in enumerate(as_completed(futures), 1):
            task = futures[fut]
            try:
                r = fut.result()
            except Exception as exc:
                r = {f: "" for f in INDEX_FIELDS}
                r.update(track_id=task[1], chunk_id=task[2], status="rejected",
                         reason=f"worker_error: {type(exc).__name__}: {exc}")
            results.append(r)
            if r["status"] == "ok":
                ok += 1
                tag = "OK  "
            else:
                rejected += 1
                tag = f"LOẠI ({r['reason']})"
            eta = (time.time() - t0) / i * (len(tasks) - i)
            print(f"[{i:>5}/{len(tasks)} | {i / len(tasks) * 100:5.1f}%] "
                  f"{tag} {r['track_id']}/{r['chunk_id']} | thành công {ok} | loại {rejected} "
                  f"| đã chạy {fmt_time(time.time() - t0)} | còn khoảng {fmt_time(eta)}",
                  flush=True)

    # ===== Ghi danh mục =====
    write_indexes(results, tracks, sep_mode, sep_error)

    if not args.keep_cache and not sep_error:
        shutil.rmtree(CACHE_DIR.parent, ignore_errors=True)

    reasons = Counter(r["reason"] for r in results if r["status"] != "ok")
    print(f"\n===== HOÀN TẤT (bước 2 mất {fmt_time(time.time() - t0)}) =====")
    print(f"Giữ lại: {ok} | Loại: {rejected}")
    for reason, n in reasons.most_common():
        print(f"  - {reason}: {n}")
    if sep_error:
        print(f"Có {len(sep_error)} bài lỗi khi tách giọng (xem tracks_index.csv); "
              f"cache được giữ lại.")
    print(f"Danh mục chunk: {CHUNKS_INDEX_CSV}")
    print(f"Danh mục bài hát: {TRACKS_INDEX_CSV}")

"""
Tiền xử lý đầy đủ: data/raw/chunks  ->  data/processed/songs

Mỗi chunk 10 giây tạo ra thư mục:
    data/processed/songs/<track_id>/<chunk_id>/
        audio.wav       bản mix đã làm sạch (16 kHz, mono, đúng 10 giây)
        vocals.wav      giọng hát đã tách khỏi nhạc nền (Demucs), cùng định dạng
        melody.wav      giai điệu chính, tổng hợp lại từ đường pitch của giọng hát
        pitch.csv       đường pitch, khung 40 ms, bước nhảy 10 ms (1001 dòng)
        mel_vocals.npy  log-mel spectrogram (80 x 1001, float16) của vocals, cùng khung 40 ms / hop 10 ms với pitch.csv
Và hai bảng danh mục:
    data/processed/chunks_index.csv   mọi chunk (kể cả chunk bị loại, kèm lý do)
    data/processed/tracks_index.csv   tổng hợp theo bài hát

Cài thư viện:
    pip install numpy scipy soundfile librosa torch demucs

Chạy từ thư mục gốc dự án:
    python .\\data\\processed\\main.py
    python .\\data\\processed\\main.py --limit-tracks 2       # chạy thử 2 bài đầu
    python .\\data\\processed\\main.py --device cuda --workers 6
    python .\\data\\processed\\main.py --keep-cache          # giữ lại cache vocals sau khi xong

Có thể dừng (Ctrl+C) và chạy lại: bước tách giọng đã làm xong cho bài nào thì được
giữ trong data/processed/_cache/ và không phải làm lại.
"""
import argparse
import csv
import math
import os
import shutil
import sys
import time
from collections import Counter, OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfiltfilt

try:  # tránh lỗi in tiếng Việt trên console Windows
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ----------------------------- Đường dẫn -----------------------------
DATA_DIR = Path(__file__).resolve().parent.parent           # .../data
SONGS_DIR = DATA_DIR / "raw" / "songs"
CHUNKS_DIR = DATA_DIR / "raw" / "chunks"
OUT_DIR = DATA_DIR / "processed" / "songs"
CACHE_DIR = DATA_DIR / "processed" / "_cache" / "vocals"
CHUNKS_INDEX_CSV = DATA_DIR / "processed" / "chunks_index.csv"
TRACKS_INDEX_CSV = DATA_DIR / "processed" / "tracks_index.csv"
METADATA_CSV = DATA_DIR / "metadata.csv"
AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")

# ----------------------------- Tham số -------------------------------
TARGET_SR = 16000
CHUNK_SEC = 10.0
TARGET_LEN = int(CHUNK_SEC * TARGET_SR)
MIN_SEC = 3.0                  # chunk ngắn hơn bị loại
MIN_RMS_DBFS = -50.0           # chunk im lặng bị loại
PEAK_TARGET = 0.95
HIGHPASS_HZ = 40

PITCH_HOP = 160                # hop 160 mẫu @16 kHz = 10 ms
PITCH_FRAME = 640              # frame 640 mẫu @16 kHz = 40 ms
FMIN = float(librosa.note_to_hz("C2"))      # ~65 Hz
FMAX = float(librosa.note_to_hz("C6"))      # ~1047 Hz
VOCAL_GATE_DBFS = -50.0        # khung vocals nhỏ hơn mức này coi là không có giọng
OCTAVE_WIN = 20               # cửa sổ (khung) để sửa lỗi nhảy quãng tám (~200 ms mỗi bên)
MAX_GAP_FRAMES = 10            # lấp khoảng ngắt <= 100 ms
MIN_VOICED_FRAMES = 6          # bỏ đoạn có giọng < 60 ms
SMOOTH_KERNEL = 9              # median filter (~90 ms) cho midi trong mỗi đoạn có giọng

MEL_NFFT = 1024                # kích thước FFT (đệm 0 để lọc mel không bị rỗng)
MEL_WIN = PITCH_FRAME          # cửa sổ phân tích 40 ms
N_MELS = 80
MELODY_AMP = 0.5

DEFAULT_MODEL = "htdemucs"

INDEX_FIELDS = [
    "track_id", "chunk_id", "status", "reason", "orig_duration_sec", "rms_dbfs",
    "voiced_ratio", "midi_median", "audio_path", "vocals_path", "melody_path",
    "pitch_path", "mel_path",
]
TRACK_FIELDS = [
    "track_id", "n_chunks", "n_ok", "n_rejected", "separation_mode",
    "mean_voiced_ratio", "separation_error",
]


# ----------------------------- Tiện ích ------------------------------
def fmt_time(sec):
    sec = int(max(0, sec))
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m:02d}m{s:02d}s"


def fmt(v, nd=3):
    return "" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def rel(path):
    return Path(path).relative_to(DATA_DIR).as_posix()


def fit_length(y, n):
    if len(y) < n:
        return np.pad(y, (0, n - len(y)))
    return y[:n]


def read_mono(path, target_sr=TARGET_SR):
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != target_sr and y.size:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    return y.astype(np.float32)


def preprocess_signal(y):
    """Bỏ DC offset và lọc thông cao."""
    y = y - y.mean()
    sos = butter(4, HIGHPASS_HZ, btype="highpass", fs=TARGET_SR, output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def find_song(track_id):
    for ext in AUDIO_EXTS:
        p = SONGS_DIR / f"{track_id}{ext}"
        if p.exists():
            return p
    return None


# ------------------------ Bước A: tách giọng hát ---------------------
def load_demucs(model_name, device_arg):
    try:
        import torch
        from demucs.pretrained import get_model
    except ImportError:
        sys.exit("Thiếu thư viện tách giọng. Cài bằng: pip install torch demucs")
    device = device_arg
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Đang nạp model Demucs '{model_name}' trên {device} "
          f"(lần đầu sẽ tải model từ internet)...", flush=True)
    model = get_model(model_name)
    model.eval()
    return model, device


def separate_vocals(model, device, path):
    """Tách giọng hát từ file âm thanh, trả về mono 16 kHz (float32)."""
    if model is None:                       # chế độ thử nghiệm --no-separation
        return read_mono(path)
    import torch
    from demucs.apply import apply_model

    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    y = y.T                                                  # (kênh, mẫu)
    if y.shape[0] == 1:
        y = np.repeat(y, model.audio_channels, axis=0)
    elif y.shape[0] > model.audio_channels:
        y = y[: model.audio_channels]
    if sr != model.samplerate:
        y = librosa.resample(y, orig_sr=sr, target_sr=model.samplerate)
    wav = torch.from_numpy(np.ascontiguousarray(y))

    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std()
    wav = (wav - mean) / (std + 1e-8)
    with torch.no_grad():
        out = apply_model(model, wav[None], device=device, shifts=1,
                          split=True, overlap=0.25, progress=False)[0]
    out = out * (std + 1e-8) + mean
    voc = out[model.sources.index("vocals")].mean(0).cpu().numpy()
    voc = librosa.resample(voc, orig_sr=model.samplerate, target_sr=TARGET_SR)
    return voc.astype(np.float32)


def cache_path(track_id, chunk_id):
    return CACHE_DIR / track_id / f"{chunk_id}.wav"


def cache_complete(track_id, chunk_files):
    return all(cache_path(track_id, c.stem).exists() for c in chunk_files)


def separate_track(model, device, track_id, chunk_files):
    """
    Tách giọng cho một bài và ghi vocals của từng chunk vào cache.
    Ưu tiên tách trên cả bài (chất lượng tốt hơn) rồi cắt theo đúng vị trí các chunk.
    Nếu không khớp với file bài gốc thì tách riêng từng chunk.
    Trả về 'song' hoặc 'chunk' (hoặc 'mix_debug' khi không tách).
    """
    (CACHE_DIR / track_id).mkdir(parents=True, exist_ok=True)
    infos = [sf.info(str(c)) for c in chunk_files]
    song = find_song(track_id)
    mode = "chunk"

    if song is not None:
        song_info = sf.info(str(song))
        same_sr = {i.samplerate for i in infos} == {song_info.samplerate}
        total = sum(i.frames for i in infos)
        if same_sr and abs(total - song_info.frames) <= 0.05 * song_info.samplerate:
            voc = separate_vocals(model, device, song)
            sr = song_info.samplerate
            start = 0
            for c, i in zip(chunk_files, infos):
                s = int(round(start / sr * TARGET_SR))
                e = int(round((start + i.frames) / sr * TARGET_SR))
                sf.write(str(cache_path(track_id, c.stem)), voc[s:e], TARGET_SR,
                         subtype="FLOAT")
                start += i.frames
            mode = "song"

    if mode == "chunk":
        for c in chunk_files:
            voc = separate_vocals(model, device, c)
            sf.write(str(cache_path(track_id, c.stem)), voc, TARGET_SR, subtype="FLOAT")

    return "mix_debug" if model is None else mode


# ---------------------- Bước B: làm sạch + đặc trưng -----------------
def clean_mix(path):
    """Đọc, kiểm tra và làm sạch bản mix. Trả về (tín hiệu hoặc None, thông tin)."""
    y = read_mono(path)
    if y.size == 0 or not np.all(np.isfinite(y)):
        return None, {"reason": "corrupt_or_nan"}
    duration = len(y) / TARGET_SR
    if duration < MIN_SEC:
        return None, {"reason": "too_short", "orig_duration_sec": duration}
    y = preprocess_signal(y)
    rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(y ** 2))) + 1e-12)
    if rms_db < MIN_RMS_DBFS:
        return None, {"reason": "silent", "orig_duration_sec": duration,
                      "rms_dbfs": rms_db}
    return y, {"orig_duration_sec": duration, "rms_dbfs": rms_db}


def runs(mask):
    """Danh sách (bắt đầu, kết thúc-không-gồm) của các đoạn True liên tiếp."""
    m = np.concatenate(([False], np.asarray(mask, dtype=bool), [False])).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def refine_pitch(f0, voiced, rms_db):
    """Sửa nhảy quãng tám, lấp khoảng ngắt ngắn, bỏ đoạn quá ngắn, làm mượt."""
    n = len(f0)
    voiced = np.asarray(voiced, dtype=bool) & np.isfinite(f0) & (rms_db > VOCAL_GATE_DBFS)
    midi = np.full(n, np.nan)
    midi[voiced] = librosa.hz_to_midi(f0[voiced])

    ref = midi.copy()                                    # 1) nhảy quãng tám
    for i in np.where(voiced)[0]:
        lo, hi = max(0, i - OCTAVE_WIN), min(n, i + OCTAVE_WIN + 1)
        d = ref[i] - np.nanmedian(ref[lo:hi])
        if abs(d) > 8:
            midi[i] = ref[i] - 12 * round(d / 12)

    for s, e in runs(~voiced):                           # 2) lấp khoảng ngắt ngắn
        if s > 0 and e < n and (e - s) <= MAX_GAP_FRAMES:
            midi[s:e] = np.interp(np.arange(s, e), [s - 1, e], [midi[s - 1], midi[e]])
            voiced[s:e] = True

    for s, e in runs(voiced):                            # 3) bỏ đoạn quá ngắn
        if e - s < MIN_VOICED_FRAMES:
            voiced[s:e] = False
            midi[s:e] = np.nan

    for s, e in runs(voiced):                            # 4) làm mượt
        if e - s >= SMOOTH_KERNEL:
            midi[s:e] = median_filter(midi[s:e], size=SMOOTH_KERNEL, mode="nearest")

    midi[~voiced] = np.nan
    return midi, voiced


def synth_melody(midi, voiced, times, n_samples):
    """Tổng hợp giai điệu (sóng sin liên tục pha) từ đường pitch đã tinh chỉnh."""
    if not voiced.any():
        return np.zeros(n_samples, dtype=np.float32)
    f0 = librosa.midi_to_hz(midi)
    good = np.where(voiced)[0]
    f0_fill = np.interp(np.arange(len(f0)), good, f0[good])   # khung trống lấy giá trị gần nhất
    t = np.arange(n_samples) / TARGET_SR
    f_s = np.interp(t, times, f0_fill)
    a_s = np.interp(t, times, voiced.astype(np.float32))
    phase = 2.0 * np.pi * np.cumsum(f_s) / TARGET_SR
    return (MELODY_AMP * a_s * np.sin(phase)).astype(np.float32)


def compute_mel(y):
    mel = librosa.feature.melspectrogram(
        y=y, sr=TARGET_SR, n_fft=MEL_NFFT, win_length=MEL_WIN, hop_length=PITCH_HOP,
        n_mels=N_MELS, fmin=30, fmax=8000, power=2.0,
    )
    db = librosa.power_to_db(mel, ref=1.0, amin=1e-10, top_db=None)
    return np.clip(db, -100.0, None).astype(np.float16)


def process_chunk(task):
    """Xử lý một chunk (chạy trong tiến trình con)."""
    wav_path, track_id, chunk_id = task
    out_dir = OUT_DIR / track_id / chunk_id
    res = {f: "" for f in INDEX_FIELDS}
    res.update(track_id=track_id, chunk_id=chunk_id)

    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)

    try:
        mix, info = clean_mix(wav_path)
        for k in ("orig_duration_sec", "rms_dbfs"):
            if k in info:
                res[k] = fmt(info[k])
        if mix is None:
            res.update(status="rejected", reason=info["reason"])
            return res

        vpath = cache_path(track_id, chunk_id)
        if not vpath.exists():
            res.update(status="rejected", reason="vocals_missing")
            return res
        voc = fit_length(read_mono(vpath), len(mix))
        voc = preprocess_signal(voc)

        gain = PEAK_TARGET / max(float(np.max(np.abs(mix))), 1e-9)
        mix = mix * gain
        voc = np.clip(voc * gain, -1.0, 1.0)             # giữ nguyên mức tương đối với mix
        valid = min(len(mix), TARGET_LEN)
        mix = fit_length(mix, TARGET_LEN).astype(np.float32)
        voc = fit_length(voc, TARGET_LEN).astype(np.float32)

        # --- pitch (khung 40 ms, hop 10 ms) trên vocals ---
        f0, vflag, vprob = librosa.pyin(
            voc, fmin=FMIN, fmax=FMAX, sr=TARGET_SR,
            frame_length=PITCH_FRAME, hop_length=PITCH_HOP,
        )
        rms = librosa.feature.rms(y=voc, frame_length=PITCH_FRAME, hop_length=PITCH_HOP)[0]
        times = librosa.times_like(f0, sr=TARGET_SR, hop_length=PITCH_HOP)
        T = min(len(f0), len(rms))
        f0, vflag, vprob, times, rms = f0[:T], vflag[:T], vprob[:T], times[:T], rms[:T]
        rms_db = 20.0 * np.log10(rms + 1e-9)

        valid_sec = valid / TARGET_SR
        in_valid = times <= valid_sec                    # khung nằm trong phần đệm 0 thì bỏ
        midi, voiced = refine_pitch(f0, vflag & in_valid, rms_db)
        f0_ref = np.where(voiced, librosa.midi_to_hz(midi), np.nan)
        midi_med = float(np.nanmedian(midi)) if voiced.any() else float("nan")
        midi_rel = midi - midi_med if voiced.any() else np.full(T, np.nan)

        melody = synth_melody(midi, voiced, times, TARGET_LEN)
        mel = compute_mel(voc)

        # --- ghi file ---
        out_dir.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_dir / "audio.wav"), mix, TARGET_SR, subtype="PCM_16")
        sf.write(str(out_dir / "vocals.wav"), voc, TARGET_SR, subtype="PCM_16")
        sf.write(str(out_dir / "melody.wav"), melody, TARGET_SR, subtype="PCM_16")
        np.save(out_dir / "mel_vocals.npy", mel)
        with open(out_dir / "pitch.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time_sec", "f0_hz", "midi", "midi_relative", "voiced",
                        "voiced_prob", "vocal_rms_dbfs"])
            for i in range(T):
                w.writerow([fmt(times[i]), fmt(f0_ref[i], 2), fmt(midi[i]),
                            fmt(midi_rel[i]), int(voiced[i]), fmt(vprob[i]),
                            fmt(rms_db[i], 1)])

        valid_frames = max(int(np.sum(in_valid)), 1)
        res.update(
            status="ok",
            voiced_ratio=fmt(voiced.sum() / valid_frames),
            midi_median=fmt(midi_med),
            audio_path=rel(out_dir / "audio.wav"),
            vocals_path=rel(out_dir / "vocals.wav"),
            melody_path=rel(out_dir / "melody.wav"),
            pitch_path=rel(out_dir / "pitch.csv"),
            mel_path=rel(out_dir / "mel_vocals.npy"),
        )
        return res

    except Exception as exc:
        shutil.rmtree(out_dir, ignore_errors=True)
        res.update(status="rejected", reason=f"error: {type(exc).__name__}: {exc}")
        return res


# ----------------------------- Chạy chính ----------------------------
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
    results.sort(key=lambda r: (r["track_id"], r["chunk_id"]))
    with open(CHUNKS_INDEX_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
        w.writeheader()
        w.writerows(results)

    with open(TRACKS_INDEX_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TRACK_FIELDS)
        w.writeheader()
        for t in tracks:
            rows = [r for r in results if r["track_id"] == t]
            oks = [r for r in rows if r["status"] == "ok"]
            vr = [float(r["voiced_ratio"]) for r in oks if r["voiced_ratio"] != ""]
            w.writerow({
                "track_id": t, "n_chunks": len(rows), "n_ok": len(oks),
                "n_rejected": len(rows) - len(oks), "separation_mode": sep_mode[t],
                "mean_voiced_ratio": fmt(float(np.mean(vr))) if vr else "",
                "separation_error": sep_error.get(t, ""),
            })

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


if __name__ == "__main__":
    main()
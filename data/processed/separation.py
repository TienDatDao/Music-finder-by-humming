"""Demucs source separation and per-track vocal cache."""

import sys

import librosa
import numpy as np
import soundfile as sf

from src.audio.feature_extractor import TARGET_SR

from .audio_io import read_mono
from .settings import AUDIO_EXTS, CACHE_DIR, SONGS_DIR


def find_song(track_id):
    for ext in AUDIO_EXTS:
        p = SONGS_DIR / f"{track_id}{ext}"
        if p.exists():
            return p
    return None


def load_demucs(model_name, device_arg, *, announce=True):
    try:
        import torch
        from demucs.pretrained import get_model
    except ImportError:
        sys.exit("Thiếu thư viện tách giọng. Cài bằng: pip install torch demucs")
    device = device_arg
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if announce:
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

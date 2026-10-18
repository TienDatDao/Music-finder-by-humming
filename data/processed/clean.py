# Step 1: Cleaning the audio file to remove noise, silence, and unwanted frequencies
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa
from scipy.signal import butter, sosfiltfilt

BASE = Path(__file__).resolve().parent
AUDIO_PATH = BASE.parent / "raw" / "chunks" / "7BKLCZ1jbUBVqRi2FVlTVw" / "chunk_14.wav"
OUT_PATH = BASE / f"{AUDIO_PATH.stem}_clean.wav"

TARGET_SR = 22050
HIGHPASS_HZ = 30
DENOISE = True
NOISE_QUANTILE = 0.10
NOISE_ALPHA = 1.0
NOISE_FLOOR = 0.15
TRIM_TOP_DB = 40
FADE_MS = 10
PEAK_TARGET_DB = -1.0

HARMONIC_MARGIN = 3.0
PERCUSSIVE_MARGIN = 1.0


def process_audio(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file nguồn: {path}")

    y, sr = sf.read(path, always_2d=True, dtype="float32")
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    y = y.mean(axis=1)

    if sr != TARGET_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)
        sr = TARGET_SR

    y = y - y.mean()
    sos = butter(4, HIGHPASS_HZ, btype="highpass", fs=sr, output="sos")
    y = sosfiltfilt(sos, y).astype(np.float32)

    if DENOISE:
        n_fft, hop = 2048, 512
        S = librosa.stft(y, n_fft=n_fft, hop_length=hop)
        mag, phase = np.abs(S), np.exp(1j * np.angle(S))
        energy = mag.sum(axis=0)
        quiet = energy <= np.quantile(energy, NOISE_QUANTILE)
        noise = mag[:, quiet].mean(axis=1, keepdims=True)
        clean_mag = np.maximum(mag - NOISE_ALPHA * noise, NOISE_FLOOR * mag)
        y = librosa.istft(clean_mag * phase, hop_length=hop, length=len(y)).astype(np.float32)

    y, _ = librosa.effects.hpss(y, margin=(HARMONIC_MARGIN, PERCUSSIVE_MARGIN))

    y, _ = librosa.effects.trim(y, top_db=TRIM_TOP_DB)

    n_fade = min(int(sr * FADE_MS / 1000), len(y) // 2)
    if n_fade > 0:
        ramp = np.linspace(0.0, 1.0, n_fade, dtype=np.float32)
        y[:n_fade] *= ramp
        y[-n_fade:] *= ramp[::-1]

    target = 10 ** (PEAK_TARGET_DB / 20)
    peak = np.max(np.abs(y))
    if peak > 0:
        y = (y * target / (peak + 1e-9)).astype(np.float32)

    return y, sr


def main():
    print(f"Bắt đầu xử lý: {AUDIO_PATH.name}...")
    y_clean, sr = process_audio(AUDIO_PATH)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sf.write(OUT_PATH, y_clean, sr, subtype="PCM_16")

    print(f"Đã lưu file giai điệu hoàn chỉnh tại: {OUT_PATH}")
    print(f"Thời lượng: {len(y_clean) / sr:.2f} giây | Sample Rate: {sr} Hz")

if __name__ == "__main__":
    main()
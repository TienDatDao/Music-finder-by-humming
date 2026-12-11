"""Audio decoding, resampling and basic signal cleaning."""

import math

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from src.audio.feature_extractor import TARGET_SR

from .settings import HIGHPASS_HZ, MIN_RMS_DBFS, MIN_SEC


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

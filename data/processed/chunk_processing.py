"""Produce processed waveform, melody, pitch and log-mel for one chunk."""

import shutil

import librosa
import numpy as np
import soundfile as sf

from src.audio.feature_extractor import (
    PITCH_FRAME, PITCH_HOP, TARGET_LEN, TARGET_SR, extract_pitch, write_pitch_csv,
)

from .audio_io import clean_mix, fit_length, preprocess_signal, read_mono
from .catalog import INDEX_FIELDS, fmt, rel
from .separation import cache_path
from .settings import OUT_DIR, PEAK_TARGET

MEL_NFFT = 1024
MEL_WIN = PITCH_FRAME
N_MELS = 80
MELODY_AMP = 0.5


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

        pitch = extract_pitch(voc, valid)
        melody = synth_melody(pitch.midi, pitch.voiced, pitch.times, TARGET_LEN)
        mel = compute_mel(voc)

        # --- ghi file ---
        out_dir.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_dir / "audio.wav"), mix, TARGET_SR, subtype="PCM_16")
        sf.write(str(out_dir / "vocals.wav"), voc, TARGET_SR, subtype="PCM_16")
        sf.write(str(out_dir / "melody.wav"), melody, TARGET_SR, subtype="PCM_16")
        np.save(out_dir / "mel_vocals.npy", mel)
        write_pitch_csv(out_dir / "pitch.csv", pitch)

        valid_frames = max(int(pitch.valid.sum()), 1)
        res.update(
            status="ok",
            voiced_ratio=fmt(pitch.voiced.sum() / valid_frames),
            midi_median=fmt(pitch.median_midi),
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

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io.wavfile as wavfile

BASE_DIR = Path(__file__).resolve().parent

CSV_PATH = BASE_DIR / "chunk_17_clean_f0.csv"

OUT_WAV = CSV_PATH.with_name(f"{CSV_PATH.stem}_piano.wav")

SR = 44100  # Chuẩn âm thanh trong trẻo


def synthesize_piano_note(freq, duration_sec, sr=SR):
    """Tổng hợp 1 nốt piano (Additive Synthesis + ADSR Envelope)."""
    num_samples = int(duration_sec * sr)
    if num_samples <= 0 or np.isnan(freq) or freq <= 0:
        return np.zeros(max(num_samples, 0))

    t = np.linspace(0, duration_sec, num_samples, endpoint=False)

    # 4 tầng họa âm mô phỏng dây đàn piano
    tone = (
        1.00 * np.sin(2 * np.pi * freq * t) +
        0.50 * np.sin(2 * np.pi * 2 * freq * t) +
        0.25 * np.sin(2 * np.pi * 3 * freq * t) +
        0.10 * np.sin(2 * np.pi * 4 * freq * t)
    )

    # Envelope: búa gõ phím nhanh (5ms) và tắt dần tự nhiên
    envelope = np.exp(-3.2 * t)
    attack_samples = min(int(0.005 * sr), num_samples // 4)
    if attack_samples > 0:
        envelope[:attack_samples] = np.linspace(0, 1, attack_samples)

    release_samples = min(int(0.01 * sr), num_samples // 4)
    if release_samples > 0:
        envelope[-release_samples:] *= np.linspace(1, 0, release_samples)

    return tone * envelope


def csv_to_piano_wav(csv_path: Path, out_path: Path):
    if not csv_path.exists():
        raise FileNotFoundError(f"Không tìm thấy: {csv_path}")

    df = pd.read_csv(csv_path)

    # Xác định độ dài bài hát từ dòng cuối cùng của CSV
    total_duration = df["time_sec"].iloc[-1] + 0.3
    total_samples = int(total_duration * SR)
    audio_track = np.zeros(total_samples, dtype=np.float32)

    # 1. Gom các dòng liên tiếp có cùng nốt thành từng nốt ngân
    note_events = []
    current_note = None
    current_freq = None
    start_time = None

    for _, row in df.iterrows():
        t = row["time_sec"]
        note = row["main_note"]
        freq = row["f0_hz"]
        active = row["is_active"]

        # Nếu là khoảng lặng / vô thanh
        if active == 0 or pd.isna(note) or str(note).strip() == "" or pd.isna(freq):
            if current_note is not None:
                note_events.append((start_time, t, current_note, current_freq))
                current_note = None
            continue

        # Đổi nốt mới
        if note != current_note:
            if current_note is not None:
                note_events.append((start_time, t, current_note, current_freq))
            current_note = note
            current_freq = freq
            start_time = t

    # Ghi lại nốt cuối
    if current_note is not None:
        note_events.append((start_time, df["time_sec"].iloc[-1], current_note, current_freq))

    # 2. Tổng hợp âm thanh cho từng nốt
    for start_t, end_t, note_name, freq in note_events:
        duration = end_t - start_t
        if duration < 0.025:  # Lọc bỏ các xung nhiễu dưới 25ms
            continue

        note_wave = synthesize_piano_note(freq, duration, sr=SR)
        start_idx = int(start_t * SR)
        end_idx = start_idx + len(note_wave)

        if end_idx > total_samples:
            note_wave = note_wave[:total_samples - start_idx]
            end_idx = total_samples

        audio_track[start_idx:end_idx] += note_wave

    # 3. Chuẩn hóa biên độ (Normalize) để không vỡ âm
    peak = np.max(np.abs(audio_track))
    if peak > 0:
        audio_track = (audio_track / peak) * 0.85

    # 4. Xuất file WAV 16-bit PCM
    audio_int16 = (audio_track * 32767).astype(np.int16)
    wavfile.write(out_path, SR, audio_int16)
    print(f"-> Đã tạo thành công: {out_path} ({total_duration:.2f}s, {len(note_events)} nốt)")


if __name__ == "__main__":
    csv_to_piano_wav(CSV_PATH, OUT_WAV)
from pathlib import Path
import librosa # type: ignore
import librosa.display # type: ignore
import matplotlib.pyplot as plt # type: ignore
import numpy as np

track_id = "5yJaXWIErrrsjQ3J0eR5aK"
current_dir = Path(__file__).resolve().parent

audio_path = (
    current_dir / "processed" / "chunks" / track_id / "chunk_6.wav"
)

# Nếu chưa cắt chunk, bạn có thể trỏ về file raw gốc:
if not audio_path.exists():
    audio_path = current_dir / "raw" / "songs" / f"{track_id}.wav"

if not audio_path.exists():
    raise FileNotFoundError(f"❌ Không tìm thấy file âm thanh tại: {audio_path}")

print(f"📂 Đang phân tích file: {audio_path.name}")

y, sr = librosa.load(audio_path, sr=22050, mono=True)


print("⏳ Đang tính toán đường cao độ (pYIN)...")
f0, voiced_flag, voiced_probs = librosa.pyin(
    y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"), sr=sr
)

times = librosa.times_like(f0, sr=sr)
valid_f0 = f0[~np.isnan(f0)]

if len(valid_f0) > 0:
    mean_f0 = np.mean(valid_f0)
    median_f0 = np.median(valid_f0)
    # Đổi tần số trung bình sang tên nốt nhạc gần nhất
    closest_note = librosa.hz_to_note(median_f0)

    print("\n" + "=" * 45)
    print("📊 KẾT QUẢ PHÂN TÍCH CAO ĐỘ:")
    print(f"  - Tần số trung bình (Mean F0):    {mean_f0:.2f} Hz")
    print(
        f"  - Tần số trung vị (Median F0):   {median_f0:.2f} Hz (~ Nốt {closest_note})"
    )
    print(f"  - Tần số cao nhất (Max F0):       {np.max(valid_f0):.2f} Hz")
    print(f"  - Tần số thấp nhất (Min F0):      {np.min(valid_f0):.2f} Hz")
    print(
        f"  - Tỷ lệ đoạn có âm thanh (Voiced): {np.sum(voiced_flag)/len(voiced_flag)*100:.1f}%"
    )
    print("=" * 45 + "\n")
else:
    print("⚠️ Không phát hiện cao độ rõ ràng trong đoạn âm thanh này.")

plt.figure(figsize=(12, 6))

D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
librosa.display.specshow(
    D, x_axis="time", y_axis="log", sr=sr, cmap="coolwarm", alpha=0.7
)

# Vẽ đè đường cao độ F0 màu xanh lá
plt.plot(times, f0, label="Đường cao độ (F0 Contour)", color="lime", linewidth=2)

plt.title(f"Phân tích Pitch Contour (F0) - {audio_path.name}", fontsize=14)
plt.xlabel("Thời gian (giây)")
plt.ylabel("Tần số (Hz)")
plt.legend(loc="upper right")
plt.tight_layout()

plt.show()
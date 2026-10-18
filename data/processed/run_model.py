from pathlib import Path

import numpy as np
import pandas as pd
import librosa
import soundfile as sf
import torch
import torch.nn as nn

# ============================================================
# 1. ĐƯỜNG DẪN
# ============================================================
BASE = Path(__file__).resolve().parent
AUDIO_IN = BASE / "chunk_17_clean.wav"                       # file âm thanh nằm cùng thư mục
OUT_DIR = BASE / "model_out"
CKPT = OUT_DIR / "melody_net.pt"                             # do train_melody_net.py tạo
OUT_WAV = OUT_DIR / AUDIO_IN.name                            # wav để nghe (cùng tên với đầu vào)
OUT_CSV = OUT_DIR / f"{AUDIO_IN.stem}.csv"                   # csv kết quả

# ============================================================
# 2. THAM SỐ (PHẢI GIỐNG train_melody_net.py; được đối chiếu với checkpoint khi nạp)
# ============================================================
SR = 22050
HOP = 512
MIDI_MIN, MIDI_MAX = 36, 96
N_CLASSES = (MIDI_MAX - MIDI_MIN + 1) + 1                    # 0 = không có tiếng
BINS_PER_OCT = 36
N_OCT = 6
CQT_BINS = BINS_PER_OCT * N_OCT
CQT_FMIN = librosa.note_to_hz("C2")
HIDDEN = 128

SNAP_TOL = 1.0         # F0 liên tục lệch nốt dự đoán quá mức này (bán âm) thì dùng nốt
MIN_RUN = 3            # nốt dự đoán ngắn hơn mức này (khung) bị coi là nhiễu và bỏ

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


# ============================================================
# 3. TIỆN ÍCH
# ============================================================
def midi_to_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def midi_to_name(m):
    m = int(round(m))
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def load_audio(path):
    y, _ = librosa.load(path, sr=SR, mono=True)              # mono, 22.050 Hz
    return y / (np.max(np.abs(y)) + 1e-9)


def cqt_feature(y):
    """Trả về [CQT_BINS, T] trong [0, 1]. Frame i ứng với thời điểm i*HOP/SR (center=True)."""
    C = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=CQT_FMIN,
                           n_bins=CQT_BINS, bins_per_octave=BINS_PER_OCT))
    db = librosa.amplitude_to_db(C, ref=np.max, top_db=80.0)
    return ((db + 80.0) / 80.0).astype(np.float32)


# ============================================================
# 4. MÔ HÌNH (PHẢI GIỐNG HỆT train_melody_net.py)
# ============================================================
class MelodyNet(nn.Module):
    """CQT [B, F, T] -> (logit nốt [B, T, N_CLASSES], F0 liên tục [B, T] đơn vị MIDI)."""

    def __init__(self, hidden=HIDDEN):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(CQT_BINS, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True,
                          bidirectional=True, dropout=0.1)
        self.note_head = nn.Linear(2 * hidden, N_CLASSES)
        self.f0_head = nn.Linear(2 * hidden, 1)

    def forward(self, x):
        h = self.conv(x).transpose(1, 2)
        h, _ = self.gru(h)
        logits = self.note_head(h)
        f0 = MIDI_MIN + torch.sigmoid(self.f0_head(h).squeeze(-1)) * (MIDI_MAX - MIDI_MIN)
        return logits, f0


def load_model(device):
    if not CKPT.exists():
        raise SystemExit(f"Chưa có checkpoint: {CKPT}. Hãy chạy train_melody_net.py trước.")
    ckpt = torch.load(CKPT, map_location=device)
    # Kiểm tra tham số khớp với lúc huấn luyện (sai là kết quả vô nghĩa)
    expected = {"sr": SR, "hop": HOP, "midi_min": MIDI_MIN, "midi_max": MIDI_MAX,
                "bins_per_oct": BINS_PER_OCT, "n_oct": N_OCT, "hidden": HIDDEN}
    if ckpt["config"] != expected:
        raise SystemExit(f"Tham số không khớp checkpoint.\n  checkpoint: {ckpt['config']}\n  file run:   {expected}")
    model = MelodyNet().to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


# ============================================================
# 5. SUY LUẬN
# ============================================================
@torch.no_grad()
def predict(model, y, device):
    feat = torch.from_numpy(cqt_feature(y)).unsqueeze(0).to(device)   # [1, F, T]
    logits, f0 = model(feat)
    pred_cls = logits[0].argmax(-1).cpu().numpy()                     # [T] lớp nốt
    f0 = f0[0].cpu().numpy()                                          # [T] đơn vị MIDI
    return pred_cls, f0


def drop_short_notes(pred_cls, min_run=MIN_RUN):
    """Bỏ các đoạn cùng một nốt mà ngắn hơn min_run khung (coi là nhiễu thoáng qua)."""
    out = pred_cls.copy()
    n, i = len(out), 0
    while i < n:
        j = i
        while j < n and out[j] == out[i]:
            j += 1
        if out[i] != 0 and j - i < min_run:
            out[i:j] = 0
        i = j
    return out


def label_notes(pred_cls):
    """Đánh số nốt: các khung liên tiếp cùng một lớp (khác 0) thuộc cùng một nốt. -1 = không có nốt."""
    note_id = np.full(len(pred_cls), -1, dtype=int)
    nid, prev = -1, 0
    for i, c in enumerate(pred_cls):
        if c != 0 and c != prev:
            nid += 1
        note_id[i] = nid if c != 0 else -1
        prev = c
    return note_id


# ============================================================
# 6. TỔNG HỢP WAV
# ============================================================
def synthesize(midi, voiced, n_samples):
    """Dựng wav từ đường F0: tổng 3 họa âm, bật/tắt theo `voiced`, làm mượt biên độ chống click."""
    t_frames = np.arange(len(midi)) * HOP / SR
    t = np.arange(n_samples) / SR

    m = midi.astype(np.float64).copy()                   # giữ cao độ cuối khi mất tiếng
    last = m[voiced][0] if voiced.any() else 60.0
    for i in range(len(m)):
        if voiced[i]:
            last = m[i]
        else:
            m[i] = last

    freq = np.interp(t, t_frames, midi_to_hz(m))         # tần số theo từng mẫu (Hz)
    phase = 2 * np.pi * np.cumsum(freq) / SR             # tích phân tần số -> pha liên tục
    wav = sum(w * np.sin(h * phase) for h, w in ((1, 1.0), (2, 0.5), (3, 0.25)))

    amp = np.interp(t, t_frames, voiced.astype(np.float64))
    k = int(0.01 * SR)
    amp = np.convolve(amp, np.ones(k) / k, mode="same")  # làm mượt ~10 ms
    wav = wav * amp
    return (0.9 * wav / (np.max(np.abs(wav)) + 1e-9)).astype(np.float32)


# ============================================================
# 7. MAIN
# ============================================================
def main():
    if not AUDIO_IN.exists():
        raise SystemExit(f"Không thấy file đầu vào: {AUDIO_IN}")
    OUT_DIR.mkdir(exist_ok=True)
    assert OUT_WAV.resolve() != AUDIO_IN.resolve(), "Đường dẫn đầu ra trùng file đầu vào!"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(device)

    y = load_audio(AUDIO_IN)
    pred_cls, f0 = predict(model, y, device)
    pred_cls = drop_short_notes(pred_cls)
    voiced = pred_cls > 0

    # Hai đầu ra phải nhất quán: nếu F0 liên tục lệch nốt quá SNAP_TOL thì dùng nốt
    note_midi = (pred_cls + MIDI_MIN - 1).astype(np.float32)
    final = np.where(np.abs(f0 - note_midi) <= SNAP_TOL, f0, note_midi)
    note_id = label_notes(pred_cls)
    times = np.arange(len(pred_cls)) * HOP / SR

    # ---- File 1: wav để nghe ----
    sf.write(OUT_WAV, synthesize(final, voiced, len(y)), SR, subtype="PCM_16")

    # ---- File 2: csv theo từng khung ----
    df = pd.DataFrame({
        "time_sec": np.round(times, 4),
        "voiced": voiced.astype(int),
        "f0_midi": np.where(voiced, np.round(final, 3), np.nan),             # ô trống = không có tiếng
        "f0_hz": np.where(voiced, np.round(midi_to_hz(final), 3), np.nan),
        "note_midi": pd.Series(np.where(voiced, note_midi, np.nan)).astype("Int64"),
        "note_name": [midi_to_name(m) if v else "" for m, v in zip(note_midi, voiced)],
        "note_id": pd.Series(np.where(voiced, note_id, np.nan)).astype("Int64"),
    })
    df.to_csv(OUT_CSV, index=False)

    print(f"Đã lưu wav: {OUT_WAV}")
    print(f"Đã lưu csv: {OUT_CSV}")
    print(f"Số khung: {len(df)} | tỷ lệ có tiếng: {voiced.mean():.2%} | số nốt: {note_id.max() + 1}")


if __name__ == "__main__":
    main()
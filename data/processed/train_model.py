import argparse
from pathlib import Path

import numpy as np
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import median_filter

# ============================================================
# 1. ĐƯỜNG DẪN
# ============================================================
BASE = Path(__file__).resolve().parent
AUDIO_IN = BASE / "chunk_17_clean.wav"                       # file âm thanh nằm cùng thư mục
OUT_DIR = BASE / "model_out"
CKPT = OUT_DIR / "melody_net.pt"

# Để train trên nhiều đoạn: sorted(BASE.glob("chunk_*_clean.wav"))
TRAIN_FILES = [AUDIO_IN]

# ============================================================
# 2. THAM SỐ
# ============================================================
SR = 22050
HOP = 512
MIDI_MIN, MIDI_MAX = 36, 96        # C2..C7 (miền F0 mô hình được phép dự đoán)
ARCH = "f0_only_v2"                # nhãn kiến trúc, để file run nhận ra checkpoint cũ

# --- đặc trưng CQT (PHẢI GIỐNG file run_melody_net.py) ---
BINS_PER_OCT = 36
N_OCT = 6
CQT_BINS = BINS_PER_OCT * N_OCT                              # 216 bin
CQT_FMIN = librosa.note_to_hz("C2")
HIDDEN = 128

# --- làm sạch F0 để tạo đích ---
CONF_MIN = 0.0            # 0 = không loại khung nào theo confidence (file 100% có tiếng)
SILENCE_DB = -60.0        # RMS thấp hơn mức này (dB so với đỉnh) mới coi là lặng; None = không có khung lặng
OCT_WINDOW = 15           # cửa sổ median làm mốc để phát hiện lỗi octave
OCT_TOL = 1.0             # sai số cho phép quanh bội số 12 bán âm
OCT_MAX_RUN = 6           # đoạn lệch octave dài hơn mức này coi là nhảy thật
MIN_SEG_FRAMES = 3        # đoạn có tiếng ngắn hơn mức này bị coi là nhiễu
MEDIAN_KERNEL = 5         # median filter (số lẻ)
GAP_MAX_FRAMES = 6        # khoảng mất tiếng tối đa được nội suy
GAP_MAX_DIFF = 1.0        # hai đầu khoảng trống lệch tối đa (bán âm)
GAP_MIN_CONF = 0.25       # confidence TB tối thiểu trong khoảng trống
NOTE_TOL = 0.7            # lệch quá mức này (bán âm) = nốt khác (chỉ dùng để ĐẾM nốt đích / nốt dự đoán)
CHANGE_FRAMES = 3         # số khung liên tiếp để xác nhận đổi nốt
MIN_NOTE_FRAMES = 4       # nốt ngắn hơn mức này được GỘP vào nốt bên cạnh

# --- huấn luyện ---
N_AUG = 6                          # số bản nhiễu ngẫu nhiên của mỗi đoạn
CROP_FRAMES = 256                  # ~6 giây mỗi mẫu
BATCH = 8
STEPS = 1200
LR = 2e-3

# --- HÀM LOSS: L = LAMBDA_F0 * L_f0 + LAMBDA_COUNT * L_count ---
LAMBDA_F0 = 0.2          # trọng số sai lệch cao độ (L_f0 tính bằng bán âm)
F0_BETA = 1.0            # ngưỡng (bán âm) đổi từ phạt bình phương sang phạt tuyến tính
LAMBDA_COUNT = 0.1      # trọng số SỐ LƯỢNG NỐT (L_count tính bằng số lần đổi nốt / giây)
SOFT_SIGMA = 0.25        # độ "sắc" khi quy F0 về nốt (bán âm): nhỏ = chặt, lớn = dung thứ rung/vibrato
COUNT_FREE_RATE = 0.0    # số lần đổi nốt / giây được MIỄN phạt (đặt gần tốc độ nốt của đích để chỉ phạt phần dư)

NOTE_CENTERS = torch.arange(MIDI_MIN, MIDI_MAX + 1, dtype=torch.float32)   # tâm các nốt: 36, 37, ..., 96


# ============================================================
# 3. TIỆN ÍCH
# ============================================================
def hz_to_midi(f):
    return 69 + 12 * np.log2(f / 440.0)


def runs(mask):
    """Danh sách (start, end_exclusive) các đoạn True liên tiếp."""
    out, n, i = [], len(mask), 0
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def rolling_nanmedian(x, win):
    n, h = len(x), win // 2
    out = np.full(n, np.nan)
    for i in range(n):
        w = x[max(0, i - h): i + h + 1]
        w = w[~np.isnan(w)]
        if w.size:
            out[i] = np.median(w)
    return out


# ============================================================
# 4. ÂM THANH -> ĐẶC TRƯNG
# ============================================================
def load_audio(path):
    y, _ = librosa.load(path, sr=SR, mono=True)              # mono, 22.050 Hz
    return y / (np.max(np.abs(y)) + 1e-9)


def cqt_feature(y):
    """Trả về [CQT_BINS, T] trong [0, 1]. Frame i ứng với thời điểm i*HOP/SR (center=True)."""
    C = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=CQT_FMIN,
                           n_bins=CQT_BINS, bins_per_octave=BINS_PER_OCT))
    db = librosa.amplitude_to_db(C, ref=np.max, top_db=80.0)
    return ((db + 80.0) / 80.0).astype(np.float32)


def augment(y, rng):
    """Thêm nhiễu trắng với SNR ngẫu nhiên. Đích luôn tính từ bản SẠCH, không phải bản này."""
    snr_db = rng.uniform(5, 25)
    noise = rng.standard_normal(len(y)).astype(np.float32)
    noise *= (np.sqrt(np.mean(y ** 2)) / 10 ** (snr_db / 20)) / (noise.std() + 1e-9)
    return (y + noise).astype(np.float32)


def silent_frames(y, n_frames):
    """Khung lặng theo NĂNG LƯỢNG (không dựa vào quyết định voiced của pYIN)."""
    if SILENCE_DB is None:
        return np.zeros(n_frames, dtype=bool)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0]
    db = 20 * np.log10(rms / (rms.max() + 1e-9) + 1e-9)
    out = np.zeros(n_frames, dtype=bool)
    m = min(n_frames, len(db))
    out[:m] = db[:m] < SILENCE_DB
    return out


# ============================================================
# 5. LÀM SẠCH F0 VÀ ĐẾM NỐT (để tạo đích / để đánh giá)
# ============================================================
def clean_f0_track(f0_hz, conf, silent):
    """
    Làm sạch chuỗi F0 của pYIN. Trả về midi (bán âm, NaN = khung lặng).
    Thứ tự: lọc confidence (đang tắt) -> sửa octave -> bỏ nhiễu rời -> làm mượt -> nội suy khoảng trống ngắn.
    """
    n = len(f0_hz)
    midi = np.full(n, np.nan)
    ok = np.isfinite(f0_hz) & (f0_hz > 0) & ~silent          # f0_hz có giá trị ở MỌI khung (fill_na=None)
    midi[ok] = hz_to_midi(f0_hz[ok])

    # (1) Lọc độ tin cậy (CONF_MIN = 0 nên không loại khung nào)
    midi[ok & (conf < CONF_MIN)] = np.nan

    # (2) Sửa lỗi octave: chỉ sửa đoạn NGẮN lệch ~±12k bán âm so với median cục bộ
    ref = rolling_nanmedian(midi, OCT_WINDOW)
    dev = midi - ref
    k = np.where(np.isnan(dev), 0, np.round(dev / 12)).astype(int)
    cand = (k != 0) & (np.abs(dev - 12 * k) < OCT_TOL)
    i = 0
    while i < n:
        if cand[i]:
            j = i
            while j < n and cand[j] and k[j] == k[i]:
                j += 1
            if j - i <= OCT_MAX_RUN:                 # đoạn dài hơn: coi là nhảy octave thật
                midi[i:j] -= 12 * k[i]
            i = j
        else:
            i += 1

    # (3) Bỏ các đoạn có tiếng quá ngắn (nhiễu rời rạc)
    for s, e in runs(~np.isnan(midi)):
        if e - s < MIN_SEG_FRAMES:
            midi[s:e] = np.nan

    # (4) Làm mượt bằng median trên từng đoạn có tiếng (giữ biên, không trơn qua khoảng trống)
    for s, e in runs(~np.isnan(midi)):
        midi[s:e] = median_filter(midi[s:e], size=MEDIAN_KERNEL, mode="nearest")

    # (5) Khoảng mất tiếng: nội suy nếu ngắn + hai đầu cùng nốt + còn bằng chứng + KHÔNG phải lặng thật
    for s, e in runs(np.isnan(midi)):
        if s == 0 or e == n:
            continue
        a, b = midi[s - 1], midi[e]
        if (e - s <= GAP_MAX_FRAMES and abs(a - b) <= GAP_MAX_DIFF
                and np.mean(conf[s:e]) >= GAP_MIN_CONF and not silent[s:e].any()):
            midi[s:e] = np.linspace(a, b, e - s + 2)[1:-1]
    return midi


def merge_short(notes):
    """Nốt ngắn hơn MIN_NOTE_FRAMES được gộp vào nốt kề (không xóa)."""
    notes = [list(t) for t in notes]
    while len(notes) > 1:
        k = next((k for k, (a, b) in enumerate(notes) if b - a < MIN_NOTE_FRAMES), None)
        if k is None:
            break
        a, b = notes[k]
        if k > 0:
            notes[k - 1][1] = b
        else:
            notes[1][0] = a
        del notes[k]
    return [tuple(t) for t in notes]


def segment_notes(midi):
    """CỨNG: gộp các khung gần cùng cao độ thành nốt. Trả về [(start, end_exclusive), ...].
    Dùng để ĐẾM nốt của đích và của dự đoán (đánh giá), không dùng trong loss."""
    out = []
    for s, e in runs(~np.isnan(midi)):
        notes, ns, i = [], s, s + 1
        while i < e:
            ref = np.median(midi[max(ns, i - 15): i])        # cao độ của nốt đang xét
            if abs(midi[i] - ref) > NOTE_TOL and i + CHANGE_FRAMES <= e:
                w = midi[i: i + CHANGE_FRAMES]
                if (np.all(np.abs(w - ref) > NOTE_TOL)
                        and np.all(np.abs(w - np.median(w)) <= NOTE_TOL)):
                    notes.append((ns, i))
                    ns = i
            i += 1
        notes.append((ns, e))
        out.extend(merge_short(notes))
    return out


# ============================================================
# 6. TẠO ĐÍCH (TARGET)
# ============================================================
def prepare_song(path, rng):
    y = load_audio(path)
    # fill_na=None: pYIN trả về cao độ "ứng viên tốt nhất" ở MỌI khung (không để NaN)
    f0_hz, voiced_flag, vprob = librosa.pyin(y, fmin=librosa.note_to_hz("C2"),
                                             fmax=librosa.note_to_hz("C7"), sr=SR,
                                             frame_length=2048, hop_length=HOP, fill_na=None)
    silent = silent_frames(y, len(f0_hz))
    midi_clean = clean_f0_track(f0_hz, np.nan_to_num(vprob), silent)

    voiced = (~np.isnan(midi_clean)).astype(np.float32)                  # 1 = khung có tiếng
    midi = np.clip(np.nan_to_num(midi_clean, nan=0.0), MIDI_MIN, MIDI_MAX).astype(np.float32)
    n_notes = len(segment_notes(midi_clean))
    dur = len(midi_clean) * HOP / SR

    # [KIỂM TRA] đích có tiếng ~100%? Tốc độ nốt của đích là bao nhiêu? (để chỉnh LAMBDA_COUNT / COUNT_FREE_RATE)
    print(f"{Path(path).name}: pYIN gốc coi là có tiếng {np.mean(voiced_flag):.1%} "
          f"-> đích có tiếng {voiced.mean():.1%} | số nốt đích: {n_notes} ({n_notes / dur:.2f} nốt/giây)")

    feats = [cqt_feature(augment(y, rng)) for _ in range(N_AUG)]
    T = min(len(midi), *[f.shape[1] for f in feats])      # cắt về cùng số khung
    return {"y": y, "T": T, "feats": [f[:, :T] for f in feats],
            "midi": midi[:T], "voiced": voiced[:T], "n_notes": n_notes}


def sample_batch(songs, rng, crop, device):
    X, M, V = [], [], []
    for _ in range(BATCH):
        s = songs[rng.integers(len(songs))]
        a = rng.integers(len(s["feats"]))                # chọn ngẫu nhiên một bản nhiễu
        st = int(rng.integers(0, s["T"] - crop + 1))
        en = st + crop
        X.append(s["feats"][a][:, st:en])                # [CQT_BINS, crop]
        M.append(s["midi"][st:en])
        V.append(s["voiced"][st:en])
    t = lambda a: torch.as_tensor(np.stack(a), dtype=torch.float32, device=device)
    return t(X), t(M), t(V)


# ============================================================
# 7. MÔ HÌNH (PHẢI GIỐNG HỆT file run_melody_net.py)
# ============================================================
class MelodyNet(nn.Module):
    """CQT [B, F, T] -> F0 liên tục [B, T], đơn vị MIDI (bán âm)."""

    def __init__(self, hidden=HIDDEN):
        super().__init__()
        # Conv1d coi mỗi bin CQT là một kênh, trượt theo trục thời gian
        self.conv = nn.Sequential(
            nn.Conv1d(CQT_BINS, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Conv1d(hidden, hidden, 5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True,
                          bidirectional=True, dropout=0.1)
        self.f0_head = nn.Linear(2 * hidden, 1)

    def forward(self, x):
        h = self.conv(x).transpose(1, 2)                     # [B, T, hidden]
        h, _ = self.gru(h)                                   # [B, T, 2*hidden]
        # sigmoid ép F0 nằm trong [MIDI_MIN, MIDI_MAX]
        return MIDI_MIN + torch.sigmoid(self.f0_head(h).squeeze(-1)) * (MIDI_MAX - MIDI_MIN)


# ============================================================
# 8. HÀM LOSS = LAMBDA_F0 * L_f0 + LAMBDA_COUNT * L_count
# ============================================================
def f0_loss(pred_midi, tgt_midi, voiced):
    """
    Thành phần 1: chênh lệch cao độ F0 tại MỖI thời điểm.
    - Đơn vị bán âm (MIDI), không phải Hz, vì Hz không tuyến tính theo cảm nhận cao độ.
    - Chỉ tính ở khung ĐÍCH có tiếng (voiced = 1).
    - Sai càng xa phạt càng nặng: bình phương khi |sai| < F0_BETA, tuyến tính khi lớn hơn.
    """
    err = F.smooth_l1_loss(pred_midi, tgt_midi, beta=F0_BETA, reduction="none")   # [B, T]
    return (err * voiced).sum() / voiced.sum().clamp(min=1.0)


def soft_notes(f0):
    """
    Quy F0 về phân bố xác suất trên các nốt bán âm (khả vi).
    f0: [B, T] (bán âm) -> p: [B, T, K], K = số nốt từ MIDI_MIN đến MIDI_MAX.
    F0 nằm đúng tâm một nốt -> gần one-hot; nằm giữa hai nốt -> chia đôi.
    """
    centers = NOTE_CENTERS.to(f0.device)
    d2 = (f0.unsqueeze(-1) - centers) ** 2                          # [B, T, K]
    return F.softmax(-d2 / (2 * SOFT_SIGMA ** 2), dim=-1)


def soft_note_changes(f0, voiced):
    """
    Số lần đổi nốt (đếm mềm) giữa các khung kề nhau.
    - TV = 0.5 * sum_k |p_t(k) - p_{t+1}(k)|: bằng 0 nếu cùng nốt, bằng 1 nếu đổi sang nốt khác,
      BẤT KỂ xa hay gần  => C A B và C A C đều là 2 lần đổi.
    - Trượt dần từ nốt này sang nốt kia vẫn chỉ tính 1 lần đổi (tổng TV dọc đường đi = 1).
    - F0 dao động quanh ranh giới giữa hai bán âm bị tính là NHIỀU lần đổi (đó là "nốt vụn").
    - Chỉ đếm cặp khung mà CẢ HAI đều có tiếng.
    Trả về (changes [B], pair_count [B]).
    """
    p = soft_notes(f0)                                              # [B, T, K]
    tv = 0.5 * (p[:, 1:] - p[:, :-1]).abs().sum(-1)                 # [B, T-1]
    pair = voiced[:, 1:] * voiced[:, :-1]                           # [B, T-1]
    return (tv * pair).sum(1), pair.sum(1)


def note_count_loss(f0, voiced):
    """
    Thành phần 2: SỐ LƯỢNG NỐT của đầu ra, tính bằng số lần đổi nốt / giây.
    Trả về (penalty, rate): penalty đưa vào loss, rate để in log.
    """
    changes, pairs = soft_note_changes(f0, voiced)
    seconds = pairs.clamp(min=1.0) * HOP / SR
    rate = changes / seconds                                        # [B] lần đổi nốt / giây
    penalty = F.relu(rate - COUNT_FREE_RATE).mean()                 # miễn phạt phần dưới COUNT_FREE_RATE
    return penalty, rate.mean()


def total_loss(f0, tgt_midi, voiced):
    l_f0 = f0_loss(f0, tgt_midi, voiced)
    penalty, rate = note_count_loss(f0, voiced)
    return LAMBDA_F0 * l_f0 + LAMBDA_COUNT * penalty, l_f0, rate


# ============================================================
# 9. HUẤN LUYỆN + LƯU CHECKPOINT
# ============================================================
def train(songs, device):
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    model = MelodyNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    crop = min(CROP_FRAMES, min(s["T"] for s in songs))

    model.train()
    for step in range(1, STEPS + 1):
        x, tm, vm = sample_batch(songs, rng, crop, device)
        f0 = model(x)
        loss, l_f0, rate = total_loss(f0, tm, vm)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 100 == 0:
            print(f"step {step:5d} | loss {loss.item():.4f} | "
                  f"L_f0 {l_f0.item():.3f} (bán âm, x{LAMBDA_F0}) | "
                  f"đổi nốt {rate.item():.2f}/giây (x{LAMBDA_COUNT})")

    config = {"arch": ARCH, "sr": SR, "hop": HOP, "midi_min": MIDI_MIN, "midi_max": MIDI_MAX,
              "bins_per_oct": BINS_PER_OCT, "n_oct": N_OCT, "hidden": HIDDEN}
    OUT_DIR.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": config}, CKPT)
    print(f"Đã lưu checkpoint: {CKPT}")
    return model


@torch.no_grad()
def evaluate(model, song, device):
    """Đánh giá nhanh trên đoạn huấn luyện (bản không nhiễu): sai lệch F0 và SỐ NỐT so với đích."""
    model.eval()
    feat = torch.from_numpy(cqt_feature(song["y"])[:, :song["T"]]).unsqueeze(0).to(device)
    f0 = model(feat)[0].cpu().numpy()
    v = song["voiced"] > 0
    mae = float(np.mean(np.abs(f0[v] - song["midi"][v]))) if v.any() else float("nan")
    n_pred = len(segment_notes(np.where(v, f0, np.nan)))             # đếm CỨNG số nốt dự đoán
    dur = song["T"] * HOP / SR
    print(f"[Đánh giá trên đoạn huấn luyện] F0 MAE: {mae:.3f} bán âm | "
          f"số nốt dự đoán: {n_pred} ({n_pred / dur:.2f}/giây) | "
          f"số nốt đích: {song['n_notes']} ({song['n_notes'] / dur:.2f}/giây)")


# ============================================================
# 10. KIỂM TRA LOSS (chạy: python train_melody_net.py --check)
# ============================================================
def sanity_check_loss():
    ref = [60, 69, 71]                                   # đích: C4 A4 B4
    cases = {"C A B        (đúng)": [60, 69, 71],
             "C A C        (sai gần)": [60, 69, 72],
             "C A E        (sai xa)": [60, 69, 64],
             "C C# C C# C C# (nốt vụn)": [60, 61, 60, 61, 60, 61]}
    total = 60                                           # mỗi kịch bản dài 60 khung
    tgt = torch.tensor([[float(m) for m in ref for _ in range(total // 3)]])
    voiced = torch.ones_like(tgt)
    print(f"{'kịch bản':28s} | số lần đổi nốt | L_f0 so với đích C A B")
    for name, seq in cases.items():
        per = total // len(seq)
        f0 = torch.tensor([[float(m) for m in seq for _ in range(per)]])
        changes, _ = soft_note_changes(f0, voiced)
        print(f"{name:28s} | {changes.item():14.3f} | {f0_loss(f0, tgt, voiced).item():.4f}")
    # Kỳ vọng: 3 kịch bản đầu cùng ~2.0 lần đổi (không phụ thuộc xa/gần), L_f0 thì khác nhau;
    #          kịch bản "nốt vụn" ~5.0 lần đổi.


# ============================================================
# 11. MAIN
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="chỉ kiểm tra hàm loss")
    args = ap.parse_args()
    if args.check:
        sanity_check_loss()
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)

    print("Chuẩn bị dữ liệu (pYIN + CQT)...")
    songs = [prepare_song(p, rng) for p in TRAIN_FILES]

    print("Huấn luyện...")
    model = train(songs, device)
    evaluate(model, songs[0], device)


if __name__ == "__main__":
    main()
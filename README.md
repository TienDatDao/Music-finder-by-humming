# 🎵 Query by Humming (QbH) - Deep Learning Project

Dự án môn học Deep Learning: **Hệ thống nhận diện bài hát thông qua giai điệu ngân nga (Query by Humming)**.

Hệ thống cho phép người dùng thu âm một đoạn huýt sáo hoặc ngân nga (humming/whistling), sau đó sử dụng mạng Deep Learning (Metric Learning / Triplet Network) để trích xuất vector đặc trưng (audio embeddings) và truy vấn bài hát tương đồng nhất trong cơ sở dữ liệu qua thư viện tìm kiếm vector tốc độ cao (FAISS).

---

## 👥 1. Phân công nhiệm vụ (Role & Task Assignment)

Nhóm gồm 3 thành viên, chia theo 3 mảng chuyên môn khép kín và liên kết trực tiếp qua input/output:

### 👤 Thành viên 1: Data Engineer & Audio Preprocessing
* **Mục tiêu chính**: Cung cấp pipeline dữ liệu chuẩn hóa và module trích xuất đặc trưng âm thanh sẵn sàng cho huấn luyện.
* **Chi tiết công việc**:
  1. **Dataset Handling**:
     * Tải và chuẩn bị bộ dữ liệu chuẩn (ví dụ: *MIR-QBSH* hoặc *IOACAS*).
     * Thu thập thêm dữ liệu ngân nga thực tế từ nhóm để làm tập test bổ sung.
     * Tạo file mapping `data/metadata.csv` đồng bộ giữa file humming và bài hát gốc.
  2. **Tiền xử lý âm thanh (`src/audio/`)**:
     * Chuẩn hóa sample rate (16 kHz hoặc 22.05 kHz), chuyển về dạng Mono.
     * Cắt lọc khoảng lặng (Voice Activity Detection - VAD) và chuẩn hóa âm lượng.
     * Tách nhạc nền (vocal separation) bằng Demucs/Spleeter cho các bài hát gốc (nếu cần loại bỏ tạp âm nhạc cụ).
  3. **Trích xuất đặc trưng**:
     * Trích xuất Log-Mel Spectrogram hoặc CQT (Constant-Q Transform).
     * Bổ sung F0/Pitch Contour (dùng `crepe` hoặc `librosa.pyin`) vì tiếng ngân nga mang thông tin cao độ là chủ yếu.
  4. **PyTorch Dataset (`src/datasets/`)**:
     * Viết class `QBHDataset` kế thừa từ `torch.utils.data.Dataset`.
     * Tạo cơ chế sinh mẫu **Triplet (Anchor - Positive - Negative)**:
       * *Anchor*: Bản thu ngân nga của bài A.
       * *Positive*: Bản thu gốc (hoặc bản humming khác) của bài A.
       * *Negative*: Đoạn âm thanh của bài B khác.
     * Thêm Data Augmentation: Pitch Shift, Time Stretch, thêm White Noise.

---

### 👤 Thành viên 2: Deep Learning Model & Training
* **Mục tiêu chính**: Xây dựng kiến trúc trích xuất embedding, huấn luyện và tối ưu hóa mô hình Metric Learning.
* **Chi tiết công việc**:
  1. **Thiết kế kiến trúc (`src/models/`)**:
     * Xây dựng Audio Feature Extractor: CNN 2D (ResNet18/34, ConvNeXt) hoặc Audio Transformer (AST).
     * Đưa đầu ra về vector nhúng cố định (ví dụ: $d = 128$ hoặc $256$) và chuẩn hóa $L_2$ ($||v||_2 = 1$).
  2. **Hàm mất mát (Loss functions)**:
     * Cài đặt **Triplet Margin Loss** hoặc **ArcFace / Supervised Contrastive Loss**.
     * Xây dựng kỹ thuật khai thác mẫu khó (**Semi-hard Negative Mining**) để tránh việc mô hình hội tụ sớm nhưng hiệu năng kém.
  3. **Pipeline huấn luyện (`train.py`)**:
     * Thiết lập chu trình huấn luyện (Training & Validation Loop).
     * Tích hợp theo dõi đồ thị loss/metric qua Weights & Biases (WandB) hoặc TensorBoard.
     * Lưu checkpoint mô hình tốt nhất (`checkpoints/best_model.pt`).
  4. **Đánh giá định lượng (`src/utils/metrics.py`)**:
     * Tính toán các độ đo chuẩn: **Top-1 Accuracy, Top-5 Accuracy, Top-10 Accuracy**.
     * Tính độ đo xếp hạng **MRR (Mean Reciprocal Rank)** trên tập test.

---

### 👤 Thành viên 3: Vector Indexing, Backend & Demo App
* **Mục tiêu chính**: Đóng gói quy trình inference, xây dựng hệ thống tìm kiếm vector và ứng dụng demo phục vụ bảo vệ đồ án.
* **Chi tiết công việc**:
  1. **Vector Database / Indexing (`src/search/`)**:
     * Viết script chạy offline: Dùng model đã huấn luyện để quét qua toàn bộ kho nhạc gốc và trích xuất vector embeddings.
     * Sử dụng **FAISS** (Facebook AI Similarity Search) để tạo chỉ mục vector (`index_storage/songs.index`) hỗ trợ tìm kiếm Cosine Similarity cực nhanh.
  2. **Pipeline suy luận (Inference Pipeline - `app/service.py`)**:
     * Nhận âm thanh đầu vào thô -> Gọi module tiền xử lý của Thành viên 1 -> Cho qua model của Thành viên 2 -> Lấy embedding -> Query top $K$ bài hát gần nhất trong FAISS index.
  3. **Giao diện Demo (`app/app.py`)**:
     * Xây dựng Web UI trực quan bằng **Gradio** hoặc **Streamlit**.
     * Cho phép:
       * Thu âm trực tiếp bằng micro từ trình duyệt hoặc upload file `.wav`/`.mp3`.
       * Hiển thị bảng xếp hạng Top 5 bài hát dự đoán kèm điểm số tương đồng (similarity score) và phát thử file nhạc gốc tương ứng.
  4. **Đóng gói & Báo cáo**:
     * Quản lý file `requirements.txt` và đóng gói Docker (nếu cần).
     * Tổng hợp slide thuyết trình và bảng kết quả thử nghiệm cho báo cáo cuối kỳ.

---

## 📁 2. Cấu trúc thư mục dự án (Project Directory Structure)

Mọi người tuân thủ cấu trúc thư mục sau để tránh xung đột mã nguồn khi làm việc qua Git:

```text
song-recognition-qbh/
├── data/
│   ├── raw/                      # Audio gốc chưa qua xử lý (.wav, .mp3)
│   │   ├── songs/                # Kho bài hát gốc
│   │   └── hummings/             # Các đoạn ngân nga
│   ├── processed/                # Dữ liệu dạng spectrogram/pitch cache (.npy, .pt)
│   └── metadata.csv              # Bảng mapping: song_id, song_name, humming_path
│
├── configs/
│   ├── base_config.yaml          # Thông số âm thanh: sr=16000, n_mels=128, hop_length=512
│   └── train_config.yaml         # Siêu tham số: batch_size, lr, margin, epochs
│
├── src/                          # Source code lõi của hệ thống
│   ├── audio/
│   │   ├── feature_extractor.py  # Chuyển đổi Raw Audio -> Spectrogram / Pitch
│   │   └── transforms.py         # Augmentation (Pitch shift, time stretch)
│   ├── datasets/
│   │   └── qbh_dataset.py        # PyTorch Dataset sinh bộ ba (Anchor, Pos, Neg)
│   ├── models/
│   │   ├── backbones.py          # Kiến trúc CNN / Transformer trích xuất vector
│   │   ├── siamese_net.py        # Mạng Siamese / Triplet Network
│   │   └── losses.py             # Triplet Loss, Semi-hard mining
│   ├── search/
│   │   └── indexer.py            # FAISS Index: build index và query vector
│   └── utils/
│       ├── metrics.py            # Tính Top-K Accuracy, MRR
│       └── checkpoint.py         # Lưu và tải trọng số mô hình
│
├── notebooks/                    # Jupyter Notebooks phục vụ EDA và kiểm thử nhanh
│   ├── 01_eda_audio.ipynb        # Phân tích phổ tín hiệu âm thanh
│   └── 02_test_faiss.ipynb       # Thử nghiệm tốc độ truy vấn FAISS
│
├── app/                          # Giao diện phục vụ Demo / Thuyết trình
│   ├── app.py                    # Web UI (Gradio / Streamlit)
│   └── service.py                # Wrapper thực hiện inference
│
├── checkpoints/                  # Chứa file weights (.pt) sau khi train
├── index_storage/                # Chứa file index FAISS (.index) và danh sách id
├── requirements.txt              # Danh sách thư viện Python
├── train.py                      # Script chính để chạy huấn luyện
├── build_index.py                # Script chạy offline để lập chỉ mục bài hát vào FAISS
└── README.md
```

---

## 🚀 3. Hướng dẫn cài đặt và sử dụng

### 3.1. Cài đặt môi trường
Khuyến khích sử dụng Conda hoặc Python venv (Python 3.10+):

```bash
# Tạo môi trường ảo
conda create -n qbh-env python=3.10 -y
conda activate qbh-env

# Cài đặt thư viện
pip install -r requirements.txt
```

### 3.2. Quy trình làm việc (Workflow giữa các thành viên)

1. **Bước 1 (Thành viên 1)**: Đặt dữ liệu vào thư mục `data/raw/` và chạy tiền xử lý:
   ```bash
   python -m src.audio.feature_extractor
   ```
2. **Bước 2 (Thành viên 2)**: Huấn luyện mô hình Deep Learning:
   ```bash
   python train.py --config configs/train_config.yaml
   ```
   *Trọng số tốt nhất sẽ tự động được lưu vào `checkpoints/best_model.pt`.*

3. **Bước 3 (Thành viên 3)**: Trích xuất embedding cho kho bài hát gốc và tạo FAISS index:
   ```bash
   python build_index.py --weights checkpoints/best_model.pt
   ```

4. **Bước 4 (Thành viên 3)**: Khởi chạy ứng dụng Web Demo:
   ```bash
   python app/app.py
   ```
   *Truy cập đường dẫn cục bộ (thường là `http://localhost:7860`) để thử nghiệm thu âm qua micro.*

---

## 📌 4. Quy ước làm việc nhóm (Git & Coding Rules)

* **Git Branching**:
  * Nhánh `main`: Chỉ chứa code đã kiểm thử thành công, không commit trực tiếp.
  * Mỗi thành viên tạo nhánh riêng:
    * `feat/data-pipeline` (Thành viên 1)
    * `feat/model-training` (Thành viên 2)
    * `feat/faiss-demo` (Thành viên 3)
* **Quy ước dữ liệu**:
  * **TUYỆT ĐỐI KHÔNG** đẩy file dữ liệu âm thanh lớn (`.wav`, `.mp3`) hoặc file checkpoint (`.pt`) nặng lên Git. Luôn cấu hình `.gitignore` cho các thư mục `data/raw/`, `data/processed/`, và `checkpoints/`.
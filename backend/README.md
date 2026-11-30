# Chạy backend

Các lệnh dưới đây dùng **PowerShell** và chạy từ thư mục gốc repository, vì `backend` được chạy dưới dạng Python module.

## 1. Cấu hình trong `backend/.env`

File `backend/.env` đã được tạo trên máy này:

```dotenv
QBH_ARTIFACTS=artifacts/qbh_pitch_combined_v2
QBH_HOST=127.0.0.1
QBH_PORT=8000
NUMBA_CACHE_DIR=.numba_cache
```

Chỉnh các giá trị trong file đó nếu đổi checkpoint hoặc cổng API. `.env` được Git bỏ qua; khi clone trên máy khác, sao chép `backend/.env.example` thành `backend/.env`.

## 2. Cài thư viện một lần

```powershell
cd 'E:\Query by humming\Music-finder-by-humming'
python -m pip install -r backend/requirements.txt
```

Backend cần bộ artifact `artifacts/qbh_pitch_combined_v2/` gồm checkpoint, FAISS index, metadata và pitch tham chiếu. Chạy API không cần tải các file âm thanh trong `data/`. Nếu chưa có `songs.faiss`, `references.csv`, `reference_tensors.npy`, `metadata.csv`, `index_manifest.json`, cần có dữ liệu processed trên máy và tạo lại bundle một lần:

```powershell
python -m backend.build_index --artifacts artifacts/qbh_pitch_combined_v2
```

## 3. Khởi động API

Khi PowerShell đang ở `E:\Query by humming\Music-finder-by-humming`:

```powershell
python .\run_backend.py
```

Lệnh đọc `backend/.env`. Nếu PowerShell đang ở thư mục khác, dùng đường dẫn tuyệt đối: `python 'E:\Query by humming\Music-finder-by-humming\run_backend.py'`.

Giữ cửa sổ PowerShell này mở. Truy cập `http://127.0.0.1:8000/health` để kiểm tra API; tài liệu API ở `http://127.0.0.1:8000/docs`.

Chế độ `music` cần Demucs để tách vocal; lần dùng đầu có thể cần tải trọng số model. Chế độ `humming` không dùng Demucs.

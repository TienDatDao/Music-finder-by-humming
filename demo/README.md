# Chạy demo

**Khởi động backend trước** theo [hướng dẫn backend](../backend/README.md). File `demo/.env` đã được tạo trên máy này:

```dotenv
QBH_API_URL=http://127.0.0.1:8000
QBH_DEMO_HOST=127.0.0.1
QBH_DEMO_PORT=7860
```

Chỉnh file này khi đổi địa chỉ API hoặc cổng demo. `.env` được Git bỏ qua; trên máy khác, sao chép `demo/.env.example` thành `demo/.env`.

Mở **cửa sổ PowerShell thứ hai**. Cài thư viện một lần từ thư mục repository:

```powershell
cd 'E:\Query by humming\Music-finder-by-humming'
python -m pip install -r demo/requirements.txt
```

Sau đó, khi PowerShell đang ở `E:\Query by humming\Music-finder-by-humming`, chạy:

```powershell
python .\run_demo.py
```

Lệnh đọc `demo/.env`; không cần truyền URL hay cổng. Nếu PowerShell đang ở thư mục khác, dùng `python 'E:\Query by humming\Music-finder-by-humming\run_demo.py'`.

Mở `http://127.0.0.1:7860`. Thu âm hoặc tải file, rồi chọn loại đầu vào:

- **Ngân nga / hát không nhạc nền:** backend làm sạch tín hiệu và trích pitch.
- **Bài hát có nhạc nền:** backend tách vocal bằng Demucs, làm sạch tín hiệu và trích pitch.

Demo gửi file đến API đang chạy tại `--api-url` và hiển thị 5 bài gần nhất. `Cosine` là điểm tương đồng, không phải xác suất nhận diện đúng.

# Hướng dẫn đóng góp cho kho mã

## Cấu trúc dự án

`src/audio/` trích pitch và tăng cường dữ liệu; `data/processed/*.py` tạo dữ liệu đã xử lý. Đặt notebook trong `training/`, API FastAPI trong `backend/`, giao diện Gradio trong `demo/`. Bài kiểm thử ở `tests/test_*.py`, tham số ở `configs/`, bundle model ở `artifacts/qbh_pitch_combined_v2/`. Git bỏ qua WAV gốc, augmentation, bản thu thử, split được sinh và `.env`; các CSV metadata và chỉ mục nhỏ vẫn được theo dõi.

## Lệnh cài đặt, chạy và phát triển

Chạy từ gốc repository. Cài thư viện bằng `python -m pip install -r backend/requirements.txt` và `python -m pip install -r demo/requirements.txt`. Mở hai terminal: `python .\run_backend.py` chạy API cổng 8000; `python .\run_demo.py` chạy giao diện cổng 7860. Cấu hình nằm trong `backend/.env` và `demo/.env`; khi clone mới, sao chép `.env.example` tương ứng. Chỉ xây lại FAISS bằng `python -m backend.build_index --artifacts artifacts/qbh_pitch_combined_v2` khi có pitch đã xử lý.

## Quy ước viết mã

Dùng bốn dấu cách trong Python; đặt tên module/hàm/biến theo `snake_case`, lớp theo `PascalCase`, hằng số bằng chữ hoa. Đặt biến đổi âm thanh dùng chung trong `src/audio/`, biểu diễn pitch suy luận trong `backend/runtime.py`. Viết phần train bằng notebook; backend và demo dùng Python. Chưa có formatter/linter; theo phong cách file lân cận và chạy `python -m py_compile` với file `.py` vừa sửa.

## Kiểm thử

Kiểm thử dùng `unittest`, file tên `tests/test_*.py`. Trong PowerShell, đặt `$env:NUMBA_CACHE_DIR='.numba_cache'`, rồi chạy `python -m unittest discover -s tests -p 'test_*.py'`. Chưa có ngưỡng coverage. Một lỗi đã biết ở `test_sparse_decoder_matches_dense_decoder_with_ties` do chữ ký API nội bộ `librosa.sequence._viterbi` không khớp; báo riêng lỗi này. Khi sửa tìm kiếm, kiểm tra cả augmentation lẫn bản ngân nga độc lập: trùng đoạn nguồn có thể làm accuracy cao giả tạo.

## Commit, pull request và dữ liệu

Viết tiêu đề commit ngắn, dạng hành động như “Add Gradio demo…” và “Stop tracking raw song audio…”. Chia thay đổi dữ liệu, model, backend, demo và notebook thành commit dễ rà soát. Pull request cần nêu thay đổi, lệnh kiểm thử, kết quả và ảnh nếu sửa giao diện. Không commit bản thu, audio sinh ra hoặc `.env`. Giữ CSV metadata/chỉ mục, trừ khi chủ đích đổi hợp đồng dữ liệu.

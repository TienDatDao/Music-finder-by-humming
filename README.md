# 🎵 Query by Humming (QbH) - Deep Learning Project

Dự án môn học Deep Learning hướng đến nhận diện bài hát thông qua giai điệu ngân nga hoặc huýt sáo. Kiến trúc mục tiêu dùng mô hình học metric để trích xuất embedding và FAISS để tìm bài hát tương đồng.

## 1. Tóm tắt kiến trúc

`Music-finder-by-humming` hiện là một **pipeline Python chạy cục bộ để chuẩn bị dữ liệu âm thanh** cho bài toán Query by Humming. Luồng tiền xử lý chia bài hát thành đoạn 10 giây, tách vocal bằng Demucs, trích xuất cao độ bằng pYIN, tổng hợp melody và tạo log-mel. Luồng làm giàu dùng các đoạn đã xử lý để tạo **15.000 cặp WAV–CSV cho 30 bài**, có manifest để truy nguồn, đối chiếu checksum và tiếp tục khi chạy lại. Công cụ `process_wav.py` nhận một WAV và xuất ba cặp audio, vocal, melody theo toàn bộ thời lượng đầu vào. PyTorch Dataset, mô hình Siamese, FAISS và Web UI nằm trong kiến trúc mục tiêu. Trong checkout được rà soát, các module dataset, model và index hiện có đều rỗng, còn các script huấn luyện, xây chỉ mục và giao diện chưa xuất hiện. Độ chính xác nhận diện, độ trễ truy vấn và tình trạng triển khai thực tế **chưa xác nhận**. [Báo cáo dữ liệu](report.md)

## 2. Sơ đồ thành phần và luồng chính

Mũi tên liền thể hiện luồng có mã triển khai. Mũi tên nét đứt thể hiện luồng nhận diện trong kiến trúc mục tiêu.

```mermaid
flowchart LR
    RAW["WAV gốc trong data/raw/songs"] --> SPLIT["data/main.py<br/>Chia đoạn 10 giây"]
    SPLIT --> PREP["data/processed/main.py<br/>Tiền xử lý theo đoạn"]
    RAW --> SEP["Demucs<br/>Tách vocal"]
    SEP --> PREP
    DSP["pYIN · xử lý cao độ · tổng hợp melody"] --> PREP
    PREP --> CHUNKS["Kho đoạn đã xử lý<br/>WAV · pitch.csv · log-mel · chỉ mục CSV"]

    META["Metadata · danh sách 30 bài"] --> AUG["augment_dataset.py<br/>Tạo mẫu · kiểm định · tự bù"]
    CHUNKS --> AUG
    DSP --> AUG
    AUG --> DATASET["data/augmented<br/>15.000 cặp WAV–CSV · manifest"]
    AUG --> REPORT["report.md"]

    ONE["Một WAV đầu vào"] --> EXPORT["process_wav.py<br/>Xuất theo toàn bộ thời lượng"]
    SEP --> EXPORT
    DSP --> EXPORT
    EXPORT --> PAIRS["audio · vocal · melody<br/>Mỗi loại có WAV và CSV"]

    DATASET -.-> TRAIN["Dataset và huấn luyện Siamese"]
    TRAIN -.-> INDEX["Embedding kho nhạc và FAISS"]
    HUM["Bản thu ngân nga"] -.-> QUERY["Suy luận và truy vấn Top-K"]
    INDEX -.-> QUERY
    QUERY -.-> UI["Giao diện demo"]
```

## 3. Bảng thành phần

| Thành phần | Vai trò | Công nghệ | Phụ thuộc | Rủi ro chính |
|---|---|---|---|---|
| `data/raw`, `data/main.py` | Lưu bài gốc và chia thành đoạn 10 giây | Python, librosa, SoundFile | Tên tệp dùng làm `track_id` cho bước sau | Git đang theo dõi 92 WAV gốc, tổng khoảng 1,82 GB. [Mã chia đoạn](data/main.py) |
| `data/processed/` | Tách vocal, làm sạch, sinh melody, pitch, log-mel và chỉ mục | Demucs/PyTorch, librosa, SciPy, multiprocessing | Đoạn thô, bài gốc, trọng số Demucs, cache vocal | Tại thời điểm rà soát, chạy lại trực tiếp cần tạo lại `data/raw/chunks`. Cache kiểm tra sự tồn tại của tệp để xác định đã hoàn tất. [Điều phối tiền xử lý](data/processed/pipeline.py) · [Tách vocal](data/processed/separation.py) |
| `feature_extractor.py`, `transforms.py`, `fast_viterbi.py` | Trích F0/MIDI, biến đổi tín hiệu và tính độ khớp cao độ | pYIN, NumPy, SciPy, Numba | Quy ước mono 16 kHz, khung 40 ms, bước 10 ms | Bộ tăng tốc thay hàm nội bộ của librosa trên bản 0.11.0. Cần kiểm tra lại khi nâng phiên bản. [Trích đặc trưng](src/audio/feature_extractor.py) · [Bộ tăng tốc](src/audio/fast_viterbi.py) |
| `augment_dataset.py`, `composite_*` | Chọn nguồn, phối hợp ít nhất hai phép biến đổi, kiểm định, lưu theo quota | Python, multiprocessing, JSON, SHA-256 | `chunks_index.csv`, WAV/CSV nguồn, danh sách 30 bài | Quota và nhiều tham số nằm trong mã. Kiểm định audio theo pitch vocal có thể làm thay đổi phân bố bản phối. [Bộ chạy](src/audio/composite_full.py) · [Chọn nguồn](src/audio/composite_sources.py) |
| `process_wav.py`, `wav_export.py` | Xuất ba cặp WAV–CSV cho một đầu vào WAV | Demucs, pYIN, SoundFile | Dùng lại hàm tách vocal và tổng hợp melody từ `data/processed` | CSV có số khung theo thời lượng. Bộ đọc của augmentation yêu cầu đúng 1.001 khung. [Công cụ xuất WAV](src/audio/wav_export.py) |
| `augment.py`, các công cụ dọn dữ liệu và `data/augmentation_runs` | Chạy thử theo chunk, lưu checkpoint, đổi tên, dọn và lưu dấu các lượt trước | Python CLI, cấu hình JSON, khóa tệp | Layout theo chunk và checkpoint từng phiên bản | Lệnh cũ có thể hướng tới cùng `data/augmented` với layout hiện tại. Riêng kho `flat-main-legacy-v1` có 29.478 WAV và 29.478 CSV tại thời điểm rà soát. [Bộ chạy cũ](src/audio/augmentation_full.py) · [Manifest dọn dữ liệu](cleanup_manifest.md) |
| `src/datasets`, `src/models`, `src/search`, `src/utils` | Vị trí dự kiến cho loader, huấn luyện, tìm kiếm và đánh giá | Kiến trúc mục tiêu dùng PyTorch và FAISS | Cần hợp đồng dữ liệu, checkpoint và ánh xạ embedding → bài hát | Các tệp chức năng hiện có đều 0 byte. Triển khai ở nơi khác **chưa xác nhận**. [Dataset](src/datasets/qbh_dataset.py) · [Mô hình](src/models/siamese_net.py) · [Chỉ mục](src/search/indexer.py) |

## 4. Các luồng nghiệp vụ quan trọng

### Chuẩn bị kho nguồn

`data/main.py` chia WAV gốc thành các đoạn. Tiền xử lý ưu tiên tách vocal trên toàn bài rồi cắt stem theo vị trí từng đoạn. Các đoạn sau đó được xử lý song song. Mỗi đoạn đạt có `audio.wav`, `vocals.wav`, `melody.wav`, `pitch.csv` tham chiếu từ vocal và `mel_vocals.npy`. Chỉ mục tại thời điểm rà soát ghi **2.110 đoạn**, gồm **2.058 đạt**, **31 quá ngắn** và **21 im lặng**. Sự tồn tại của các tệp mà 2.058 dòng đạt tham chiếu đã được đối chiếu. [Xử lý từng đoạn](data/processed/chunk_processing.py) · [Chỉ mục đoạn](data/processed/chunks_index.csv)

### Làm giàu và kiểm định

Bộ chạy mặc định lấy 30 bài đầu theo thứ tự trong metadata thông qua danh sách cấu hình. Mỗi bài có quota 167 audio, 167 vocal và 166 melody. Mỗi mẫu kết hợp ít nhất hai phép biến đổi, ví dụ dịch cao độ, đổi tốc độ, chỉnh gain, thêm nhiễu, EQ, nén dải động hoặc tạo vang phòng.

Pitch được đo lại trên tín hiệu đầu ra. Điều kiện giữ mẫu gồm khớp tối thiểu 80% khung voiced tham chiếu trong ±50 cent, sai số trung vị tối đa 25 cent, không lệch quãng tám và tối đa 40 khung voiced thừa. Khi một ứng viên bị loại, chương trình thử ứng viên khác của cùng bài. Nếu còn thiếu, chương trình thử tiếp các tổ hợp nhẹ và mở rộng lưới tham số. Mỗi cặp được lưu kèm manifest để có thể tiếp tục sau gián đoạn. Lượt rà soát đã đối chiếu checksum của **15.000 WAV và 15.000 CSV** với 90 manifest. [Danh sách bài](configs/composite_pilot_tracks.txt) · [Kiểm định pitch](src/audio/composite_augmentation.py) · [Lưu và khôi phục cặp WAV–CSV](src/audio/composite_store.py)

### Xuất từ một WAV

`process_wav.py` chuyển bản phối về mono 16 kHz, tách vocal và tổng hợp melody từ đường cao độ của vocal. Công cụ giữ toàn bộ thời lượng và xuất `audio.wav` + `audio.csv`, `vocal.wav` + `vocal.csv`, `melody.wav` + `melody.csv`. Pitch được đo riêng trên từng WAV đã lưu theo mốc 10 ms. Bài kiểm thử hiện dùng vocal giả lập. Kiểm thử tích hợp công cụ này với trọng số Demucs thật **chưa xác nhận**. [CLI WAV đơn](process_wav.py) · [Kiểm thử xuất WAV](tests/test_wav_export.py)

### Nhận diện từ tiếng ngân nga

Luồng dự kiến là thu âm → trích đặc trưng → tạo embedding → tìm Top-K → trả tên bài. Dữ liệu humming thật, quy tắc chia tập, checkpoint, chỉ mục FAISS và kết quả truy vấn đầu cuối **chưa xác nhận**.

## 5. Điểm mạnh, điểm yếu và rủi ro

### Điểm mạnh

- Pipeline có ranh giới giữa tách nguồn, biến đổi, kiểm định, lưu và báo cáo. Manifest lưu nguồn, thứ tự phép biến đổi, tham số và checksum để truy ngược tới đoạn gốc.
- Bộ chạy làm giàu lưu tiến độ theo từng cặp. Kiểm thử xác nhận khả năng khôi phục khi tiến trình gián đoạn sau lúc ghi WAV và trước lúc ghi CSV. [Kiểm thử khôi phục](tests/test_composite_store.py)
- Kho chính đã đạt 500 cặp mỗi bài. Riêng nội dung WAV và CSV của 15.000 cặp có dung lượng khoảng 5,35 GB. [Thống kê kho chính](report.md)

### Điểm yếu và rủi ro

| Mức | Phát hiện | Tác động |
|---|---|---|
| **Cao** | **4.987/5.010 mẫu `audio` được hạ nhạc nền bằng vocal tham chiếu.** | Nếu cần đại diện cho bản phối đầy đủ, tập huấn luyện có thể nghiêng về tín hiệu giống vocal. Ảnh hưởng lên truy vấn tiếng ngân nga thật **chưa xác nhận**. [Thống kê hạ nhạc nền](report.md#thống-kê) |
| **Cao** | **15.000 cặp được biến đổi từ 626 đoạn nguồn.** | Chia train/test ngẫu nhiên theo tệp có thể đưa các biến thể rất gần nhau vào cả hai tập và làm điểm đánh giá cao hơn thực tế. Kiểm tra SHA-256 phát hiện trùng từng byte. |
| **Cao** | **Chạy tiền xử lý với `--limit-tracks` vẫn ghi lại hai chỉ mục toàn cục.** Hàm xử lý từng đoạn cũng xóa thư mục đầu ra của đoạn trước khi dựng lại. | Chạy thử trên một phần dữ liệu có thể làm chỉ mục mất các bài ngoài phạm vi thử. Gián đoạn có thể làm mất đầu ra cũ của đoạn đang dựng. [Ghi chỉ mục](data/processed/catalog.py) |
| **Trung bình** | Đoạn nguồn dùng `vocals.wav` và `pitch.csv` tham chiếu từ vocal. Augmentation dùng cặp theo nhóm. Công cụ WAV đơn xuất CSV theo toàn bộ thời lượng. | Loader cần biết loại dữ liệu đang đọc. Bộ đọc 1.001 khung sẽ từ chối CSV dài hơn do `process_wav.py` tạo. |
| **Trung bình** | `requirements.txt` chỉ khai báo `librosa`. `data/.md` mô tả các script MelodyNet hiện vắng mặt. Tại lúc rà soát, một số module có trong workspace chưa được Git theo dõi. | Người clone repo có thể thiếu mã hoặc thư viện để tái lập pipeline. [Phụ thuộc](requirements.txt) · [Tài liệu cũ](data/.md) |

## 6. Câu hỏi cần làm rõ trước khi thay đổi

1. **Mục tiêu ưu tiên chưa xác nhận.** Nhóm muốn hoàn thành demo nhận diện, ổn định pipeline dữ liệu hay mở rộng số bài trước?
2. **Phần triển khai ngoài checkout chưa xác nhận.** Nhóm có mã train, FAISS, UI hoặc checkpoint ở nhánh từ xa, repo khác hay máy thành viên nào không?
3. **Dữ liệu đánh giá chưa xác nhận.** Nhóm đã có bản thu ngân nga thật gắn `track_id` chưa? Có thể tách người thu hoặc phiên thu giữa các tập không?
4. **Vai trò của `audio` chưa xác nhận.** Nhóm này cần đại diện cho bản phối đầy đủ hay ưu tiên làm rõ giai điệu bằng cách hạ nhạc nền?
5. **Yêu cầu triển khai chưa xác nhận.** Hệ thống dự kiến chạy demo trên một máy hay phục vụ nhiều người? Kho nhạc mục tiêu và độ trễ chấp nhận được là bao nhiêu?

## 7. Đề xuất cải tiến theo ưu tiên

| Ưu tiên | Đề xuất | Kết quả cần đạt |
|---|---|---|
| **P0** | Cô lập đầu ra chạy thử khỏi kho chính. Ghi chỉ mục và thư mục đoạn qua vùng tạm, rồi công bố sau khi kiểm tra đủ tệp. Định danh cache theo nguồn, cấu hình và phiên bản model. | Chạy thử hoặc bị gián đoạn vẫn giữ được kho đang dùng. |
| **P0** | Định nghĩa hợp đồng dữ liệu có phiên bản cho đoạn nguồn, mẫu làm giàu và WAV toàn bài. Ghi rõ `track_id`, `source_chunk_id`, nhóm, thời lượng, mốc pitch và phiên bản pipeline. Cập nhật tài liệu và khai báo phụ thuộc trực tiếp. | Loader đọc đúng mỗi loại đầu ra. Thành viên khác dựng lại được môi trường từ repo. |
| **P1** | Dựng bộ đánh giá bằng bản thu ngân nga thật. Giữ các biến thể từ cùng đoạn nguồn trong cùng một tập. Đo Top-1, Top-5 và MRR, đồng thời so sánh riêng audio, vocal và melody. | Có số đo để quyết định việc hạ nhạc nền và số lượng mẫu làm giàu có giúp nhận diện hay không. |
| **P1** | Làm luồng truy vấn đầu cuối nhỏ, từ WAV ngân nga đến Top-K có `track_id`. Có thể dùng so khớp đường pitch làm mốc so sánh trước khi tích hợp Siamese và FAISS. | Có demo kiểm chứng được và số đo để đánh giá mô hình học sâu. |
| **P2** | Tách xử lý tín hiệu dùng chung khỏi mã quản lý kho. Thống nhất CLI hiện hành và tách riêng công cụ dùng cho các lượt lịch sử. Đo thời gian xử lý, I/O và dung lượng trước khi chọn cách lưu hoặc chạy phân tán. | Giảm phụ thuộc giữa các công cụ và có căn cứ để mở rộng. |

Nếu đích gần nhất là demo, ưu tiên luồng truy vấn đo được trên bản ngân nga thật để xác định nhóm mẫu nào cải thiện kết quả nhận diện.

## Cách chạy các công cụ hiện có

Các lệnh chạy từ thư mục gốc repo. Dùng môi trường Python 3.10 trở lên theo quy ước dự án. Cài thư viện trong `requirements.txt` và cài `torch`, `demucs` cho luồng tách vocal. Lần đầu nạp Demucs có thể cần tải trọng số.

### Xuất ba cặp WAV–CSV từ một tệp

```powershell
python process_wav.py "bai_hat.wav" --output-dir "ket_qua"
```

Chọn tên thư mục đầu ra mới. Bỏ `--output-dir` để lưu vào thư mục `<tên-tệp>_processed` cạnh WAV nguồn.

### Dựng kho đoạn nguồn

```powershell
python data/main.py
python data/processed/main.py --device auto
```

Lệnh thứ nhất tạo các đoạn thô từ `data/raw/songs`. Lệnh thứ hai dựng lại đầu ra tiền xử lý và ghi lại chỉ mục toàn cục. Dùng bản sao của kho dữ liệu khi thử chạy `--limit-tracks` với chỉ mục hiện tại.

### Làm giàu dữ liệu và cập nhật thống kê

```powershell
python augment_dataset.py
```

Bộ chạy xác minh các nhóm hiện có, chỉ bổ sung phần thiếu và cập nhật `report.md`. Chạy `python augment_dataset.py --report-only` nếu chỉ cần đối chiếu kho hiện tại và viết lại thống kê.

## Phân công dự kiến và quy ước Git

- **Data Engineer & Audio Preprocessing** phụ trách chuẩn bị dữ liệu, tiền xử lý, trích đặc trưng và loader. Nhánh `feat/data-pipeline`.
- **Deep Learning Model & Training** phụ trách mô hình embedding, metric learning, đánh giá và checkpoint. Nhánh `feat/model-training`.
- **Vector Indexing, Backend & Demo App** phụ trách xây chỉ mục, truy vấn Top-K và giao diện demo. Nhánh `feat/faiss-demo`.

Nhánh `main` chứa mã đã kiểm thử. Nhóm làm việc trên nhánh tính năng. Dữ liệu âm thanh lớn và checkpoint nên được lưu riêng ngoài Git.

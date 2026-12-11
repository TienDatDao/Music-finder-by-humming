# Báo cáo phát triển hệ thống nhận diện bài hát qua giọng ngân nga

Hệ thống nhận một đoạn ngân nga và trả về danh sách bài hát theo thứ hạng. Ba phiên bản thay đổi ở hai bước khác nhau. **V1 → V2** thay đổi dữ liệu huấn luyện của CNN. **V2 → V3** bổ sung cách so khớp và xếp hạng khi suy luận. Lần đánh giá chung gần nhất dùng **32 bài ứng viên, 662 đoạn tham chiếu và 418 bản ngân nga thật**. [Notebook huấn luyện](train_combined.ipynb) · [Notebook đối chiếu V2 và V3](v3/evaluate_v3.ipynb)

## 1. Tổng quan các phiên bản

| Phiên bản | Dữ liệu huấn luyện hoặc hiệu chỉnh | Deep learning và truy hồi |
|---|---|---|
| **V1** | Huấn luyện trên 15.000 cặp WAV/pitch augmentation của 30 bài trước lọc chất lượng. | CNN 1D học embedding cao độ. Xếp hạng bài bằng độ tương đồng giữa embedding truy vấn và embedding các đoạn gốc. |
| **V2** | Kết hợp augmentation và pitch vocal gốc trong cùng quy trình chia tập theo đoạn nguồn. | Giữ kiến trúc CNN của V1. FAISS lập chỉ mục embedding, với kho tham chiếu theo độ dài cho truy vấn ngắn. |
| **V3** | Dùng checkpoint V2 đã cố định. Hiệu chỉnh trọng số gộp hạng trên split validation. | Giữ CNN V2 và thêm nhánh Subsequence DTW. Cấu hình được chọn trong lượt đo mới nhất xếp hạng bằng DTW. |

## 2. Kiến trúc deep learning dùng chung

### Biểu diễn đầu vào

Âm thanh được đưa về mono 16 kHz. Bộ trích cao độ **pYIN** ước lượng tần số cơ bản (F0) bằng cửa sổ 40 ms và bước 10 ms, sau đó biểu diễn F0 theo MIDI. Khi chuẩn bị dữ liệu từ nhạc gốc, **Demucs htdemucs** có thể được dùng để tách vocal trước bước ước lượng cao độ. CNN truy hồi nhận đường cao độ và mặt nạ voiced. [Trích cao độ](../src/audio/feature_extractor.py) · [Tách vocal](../data/processed/separation.py)

CNN nhận tensor **2 × 500**. Hai kênh là MIDI tương đối và mặt nạ voiced, tức cờ cho biết khung có cao độ hợp lệ. Tensor dùng lưới **50 Hz** cho đoạn tối đa **10 giây**. Ở các khung voiced, giá trị cao độ được tính bằng `(MIDI − trung vị MIDI voiced) / 12` và giới hạn trong khoảng `[−3, 3]`. Các khung thiếu cao độ hoặc được đệm có giá trị 0. Một truy vấn cần ít nhất 25 khung voiced hợp lệ. Việc lấy cao độ tương đối giúp mô hình so sánh hình dạng giai điệu khi người dùng ngân nga ở tông khác. [Hàm tạo tensor](../backend/runtime.py#L10)

### Bộ mã hóa PitchEncoder

| Tầng | Cấu hình | Kích thước đầu ra |
|---|---|---|
| Đầu vào | Hai kênh cao độ tương đối và voiced | 2 × 500 |
| Khối tích chập 1 | Conv1D 32 kênh → GroupNorm 8 nhóm → ReLU | 32 × 250 |
| Khối tích chập 2 | Conv1D 64 kênh → GroupNorm 8 nhóm → ReLU | 64 × 125 |
| Khối tích chập 3 | Conv1D 128 kênh → GroupNorm 8 nhóm → ReLU | 128 × 63 |
| Pooling và làm phẳng | Adaptive Average Pooling về 8 bước thời gian → Flatten | 1.024 |
| Chiếu embedding | Linear 1.024 → 128, sau đó chuẩn hóa L2 | 128 |
| Đầu phân loại phụ | Linear 128 → số lớp bài hát | 30, 92 hoặc 32 tùy checkpoint |

Ba tầng Conv1D đều dùng kernel **5**, stride **2** và padding **2**. Bộ mã hóa có **183.392 tham số**. Với 32 lớp, đầu phân loại có thêm 4.128 tham số, đưa tổng số lên **187.520**. Khi truy hồi, hệ thống dùng embedding 128 chiều. Chỉ mục FAISS `IndexFlatIP` tính tích vô hướng trên các embedding đã chuẩn hóa L2, tương đương cosine. Điểm của mỗi bài là điểm cao nhất trong các đoạn tham chiếu của bài đó. [Mã PitchEncoder](../backend/runtime.py#L40) · [Xây chỉ mục FAISS](../backend/build_index.py)

### Cách huấn luyện

Trong mỗi batch, hệ thống tạo hai biến thể của cùng một tensor bằng cách thêm nhiễu Gaussian vào cao độ và bỏ ngẫu nhiên 2% khung voiced. Hai biến thể đi qua **cùng một CNN** và tạo thành cặp dương. Các mẫu của bài khác làm cặp âm. Những đoạn khác thuộc cùng bài được bỏ khỏi tập âm, vì chúng có thể chứa các giai điệu khác nhau. Loss kết hợp **contrastive loss** với nhiệt độ **0,1** và **0,5 lần cross-entropy phân loại bài hát**. Quy trình dùng AdamW, learning rate **0,001**, weight decay **0,0001** và batch size **64**. [Notebook và mã loss](train_combined.ipynb)

## 3. V1 → V2 — Thay đổi dữ liệu và cách đánh giá

### V1. Huấn luyện từ augmentation

V1 huấn luyện CNN trên ba nhóm dữ liệu tạo từ các đoạn nhạc nguồn của 30 bài. Ba nhóm gồm bản phối `audio`, giọng hát đã tách `vocal` và giai điệu tổng hợp `melody`. Sau lọc chất lượng của biểu diễn cao độ, các tập train, validation và test có lần lượt **9.065**, **2.956** và **2.870** mẫu. Kho tìm kiếm có **1.912 đoạn gốc của 92 bài**. Phạm vi 30 lớp huấn luyện và 92 bài tham chiếu vì thế là hai số khác nhau. [Notebook V1 trong lịch sử Git](https://github.com/TienDatDao/Music-finder-by-humming/blob/8e4a9ad40f28802346e7698b733dcdc53e581f06/training/train.ipynb)

Notebook V1 ghi **97,21% Top‑1**, **99,20% Top‑5** và **MRR 0,9815** trên test augmentation. Khi đo, đoạn gốc tạo ra truy vấn vẫn có thể nằm trong kho tham chiếu. Điểm này phản ánh khả năng tìm lại bài từ các biến thể có đoạn nguồn tương ứng trong kho. Bảng benchmark ở phần 5 dùng điều kiện đánh giá khác. [Kết quả V1 đã lưu](https://github.com/TienDatDao/Music-finder-by-humming/blob/8e4a9ad40f28802346e7698b733dcdc53e581f06/training/train.ipynb)

### V2. Bổ sung pitch vocal gốc

V2 bổ sung `original_vocal_pitch` vào tập huấn luyện, bên cạnh ba nhóm augmentation. Pitch của đoạn gốc và toàn bộ biến thể tạo từ đoạn đó được đưa vào **cùng một split**. Bản V2 ban đầu kết hợp augmentation của 30 bài với pitch gốc của 92 bài. Lần huấn luyện lại cho báo cáo này dùng đúng **32 bài có bản ngân nga**, với **16.000 mẫu augmentation và 699 đoạn pitch gốc** trước lọc chất lượng. Notebook chạy đủ **30 epoch**, chọn **epoch 26** theo Top‑1 validation và lập chỉ mục cho **662 đoạn tham chiếu**. [V2 ban đầu](https://github.com/TienDatDao/Music-finder-by-humming/blob/8e4a9ad40f28802346e7698b733dcdc53e581f06/training/train_combined.ipynb) · [Notebook V2 trên 32 bài](train_combined.ipynb)

Khi đo test nội bộ mới, hệ thống bỏ khỏi phép so khớp đúng đoạn tham chiếu có cùng `track_id/chunk_id` với truy vấn. Một phép kiểm tra lịch sử trên cùng checkpoint V2 và cùng tập augmentation cho thấy Top‑1 thay đổi từ **97,49% khi giữ đoạn nguồn** xuống **7,98% khi loại đoạn đó**. Kết quả này cho thấy việc tìm lại đoạn gốc có thể đóng góp lớn vào accuracy. [Notebook kiểm tra đoạn nguồn trong lịch sử Git](https://github.com/TienDatDao/Music-finder-by-humming/blob/8e4a9ad40f28802346e7698b733dcdc53e581f06/training/evaluate_augmentation.ipynb)

## 4. V2 → V3 — Bổ sung Subsequence DTW

V3 bổ sung một nhánh **Subsequence Dynamic Time Warping (DTW)** bên cạnh nhánh CNN. CNN vẫn dùng checkpoint huấn luyện ở V2. DTW là thuật toán quy hoạch động căn chỉnh hai đường cao độ. Nó cho phép truy vấn khớp với một đoạn con trong tham chiếu và cho phép kéo giãn hoặc nén cục bộ theo thời gian. Nhánh này dùng đường cao độ từ 50 Hz giảm xuống **12,5 Hz**, cắt khoảng im lặng ở hai đầu và áp dụng phạt thay đổi bước căn chỉnh **0,06**. Điểm DTW của mỗi bài là khoảng cách thấp nhất trong các đoạn tham chiếu của bài đó. [Mã Subsequence DTW](v3/dtw.py)

### 4.1. Kiến trúc truy hồi V3

**Hình 1.** Luồng truy vấn, kho tham chiếu và hai nhánh xếp hạng trong notebook V3.

```mermaid
flowchart TB
    subgraph query["Chuẩn bị truy vấn"]
        hum["WAV ngân nga thật<br/>Mono PCM16 · 16 kHz"] --> window["Cửa sổ 3–10 giây<br/>Bước dịch 10 giây"]
        window --> clean["Bỏ DC · thông cao 40 Hz<br/>Kiểm tra mức âm<br/>Chỉnh gain và đệm"]
        clean --> pitch["pYIN → F0 và voiced<br/>Khung 40 ms · bước 10 ms"]
        pitch --> tensor["Tensor chung 2 × 500<br/>50 Hz · MIDI tương đối<br/>Mặt nạ voiced ≥25 khung"]
        csv["Pitch CSV<br/>Validation và test nội bộ"] --> tensor
    end

    subgraph reference["Kho tham chiếu"]
        original["Pitch vocal gốc đã lọc<br/>662 đoạn thuộc 32 bài"] --> tensors["Tensor tham chiếu<br/>662 × 2 × 500"]
        checkpoint["CNN V2 cố định<br/>Checkpoint epoch 26"] -.-> faiss["FAISS IndexFlatIP<br/>Chỉ mục 10 giây<br/>Cache theo độ dài"]
        tensors --> faiss
        tensors --> contours["Đường pitch tham chiếu<br/>Hạ mẫu và chuẩn hóa như truy vấn DTW"]
    end

    subgraph cnn["CNN · cosine"]
        conv["Conv1D 2→32→64→128<br/>Kernel 5 · stride 2 · padding 2<br/>Mỗi tầng dùng GroupNorm và ReLU"]
        conv --> embedding["Adaptive AvgPool1D về 8 bước<br/>Flatten 1.024 → Linear 128 → L2"]
        embedding --> cosine["So cosine qua FAISS<br/>Lấy điểm cao nhất theo bài"]
    end

    subgraph dtw["DTW · khoảng cách"]
        prepare["Hạ mẫu 4 khung/lần → 12,5 Hz<br/>Cắt hai đầu unvoiced<br/>Căn giữa theo trung vị pitch"]
        prepare --> align["Subsequence DTW<br/>Căn chỉnh vị trí và tốc độ<br/>Phạt đổi bước 0,06"]
        align --> distance["Lấy khoảng cách thấp nhất theo bài"]
    end

    tensor --> conv
    tensor --> prepare
    checkpoint -.-> conv
    faiss --> cosine
    contours --> align
    cosine --> aggregate["Chọn phạm vi xếp hạng<br/>Theo cửa sổ hoặc gộp theo bản thu"]
    distance --> aggregate
    aggregate --> rrf["Đổi điểm mỗi nhánh thành hạng<br/>Gộp RRF với hằng số 10"]
    weight["Trọng số DTW w = 1,0<br/>Chốt trên validation nội bộ"] -.-> rrf
    rrf --> result["Danh sách bài theo thứ hạng<br/>Tính Top‑1, Top‑5 và MRR"]

    classDef encoded fill:#e9efff,stroke:#3659a2,color:#14284e;
    classDef matching fill:#e5f5ef,stroke:#26765f,color:#15382f;
    classDef tuned fill:#fff2d7,stroke:#946015,color:#472d09;
    class checkpoint,conv,embedding,faiss,cosine encoded;
    class contours,prepare,align,distance matching;
    class weight,rrf,result tuned;
```

| Điểm cần đọc trong sơ đồ | Quy tắc thực hiện |
|---|---|
| Chia cửa sổ | Bản thu 3–10 giây tạo một cửa sổ. Với bản dài hơn, phần đuôi còn từ 5 giây được phủ thêm bằng cửa sổ 10 giây kết thúc ở cuối bản thu. |
| Tham chiếu cho CNN | Truy vấn đủ 10 giây dùng chỉ mục gốc. Truy vấn ngắn dùng chỉ mục theo thời lượng, tạo từ các cửa sổ cắt trên tensor tham chiếu. |
| Tham chiếu cho DTW | DTW chấm độc lập trên kho 662 đoạn tham chiếu, cho phép bắt đầu và kết thúc ở các vị trí khác nhau trong đoạn đích. |
| Chấm dữ liệu nội bộ | Bỏ tham chiếu có cùng `track_id/chunk_id` với truy vấn trong cả hai nhánh. |
| Gộp theo bản thu | Với mỗi bài ứng viên, lấy cosine lớn nhất sau khi làm tròn 4 chữ số và khoảng cách DTW nhỏ nhất trên các cửa sổ của bản thu. Sau đó đổi điểm thành hạng và gộp RRF. |

Điểm RRF là `(1 − w) / (10 + hạng CNN) + w / (10 + hạng DTW)`. Notebook thử năm trọng số từ **0 đến 1, bước 0,25** và chọn theo macro Top‑1 trên validation nội bộ. Trọng số **1,0** được cố định trước khi chấm test, nên thứ hạng V3 của lượt chạy này đến từ DTW. [Cửa sổ và chấm theo nhánh](v3/benchmark.py) · [Tiền xử lý truy vấn và CNN](v3/v2_candidates.py) · [Hiệu chỉnh, gộp theo bản thu và xếp hạng](v3/evaluate_v3.ipynb)

### 4.2. Data pipeline từ nhạc gốc đến benchmark

**Hình 2.** Luồng chuẩn bị dữ liệu, huấn luyện encoder, hiệu chỉnh V3 và đánh giá trên bản ngân nga thật.

```mermaid
flowchart TB
    catalog["Danh mục 92 bài"] --> scope["Chọn 32 bài có bản ngân nga xác minh"]
    real["418 bản ngân nga thật có nhãn"] -.->|Danh sách track_id có mẫu| scope

    subgraph processing["Tiền xử lý nhạc gốc"]
        raw["Nhạc gốc của 32 bài"] --> chunk["Chia mốc 10 giây<br/>Tách vocal Demucs theo mốc"]
        chunk --> dsp["Làm sạch và chuẩn hóa WAV<br/>pYIN trên vocal · tổng hợp melody"]
        dsp --> processed["715 đoạn lập chỉ mục<br/>699 đoạn đạt · 16 đoạn bị loại<br/>WAV, pitch CSV, log-Mel"]
    end
    scope --> raw

    subgraph dataset["Tạo và chia dataset"]
        augmented["Augmentation từ audio, vocal, melody<br/>Đo lại pYIN · QC cao độ · SHA‑256<br/>16.000 cặp WAV/pitch · 500 cặp mỗi bài"]
        originals["699 đường pitch vocal gốc"]
        augmented --> combined["16.699 hàng dữ liệu kết hợp"]
        originals --> combined
        combined --> split["Chia theo track_id/chunk_id<br/>Mục tiêu 60/20/20 theo nhóm nguồn"]
        split --> train["Train<br/>10.274 hàng"]
        split --> val["Validation<br/>3.217 hàng"]
        split --> test["Test nội bộ<br/>3.208 hàng"]
    end
    processed --> augmented
    processed --> originals

    subgraph fit["Huấn luyện · hiệu chỉnh"]
        encoder["CNN V2 · 30 epoch<br/>Loss contrastive + 0,5 CE<br/>Chọn epoch 26 theo Top‑1"]
        bundle["Bundle chung của V2/V3<br/>best.pt · FAISS · tensor tham chiếu<br/>662 đoạn gốc đủ cao độ"]
        encoder --> bundle
        subset["183 mẫu augmentation validation<br/>Tối đa 2 đoạn nguồn mỗi bài và loại mẫu"]
        subset --> calibrate["Thử 5 trọng số RRF<br/>Chọn w = 1,0 trên validation"]
        bundle --> calibrate
    end
    train --> encoder
    val -->|Chọn checkpoint| encoder
    val --> subset
    originals -->|Tạo kho tham chiếu| bundle

    subgraph eval["Đánh giá mô hình"]
        internal["Test nội bộ<br/>Đọc pitch CSV · bỏ đúng đoạn nguồn"]
        external["Test humming độc lập<br/>418 WAV → 814 cửa sổ<br/>619 cửa sổ đủ 10 giây"]
        benchmark["So V2 và V3 trên cùng 32 bài<br/>Top‑1, Top‑5, MRR theo bản thu và cửa sổ"]
        internal --> benchmark
        external --> benchmark
    end
    test --> internal
    real --> external
    bundle --> benchmark
    calibrate --> benchmark

    classDef corpus fill:#e5f5ef,stroke:#26765f,color:#15382f;
    classDef learned fill:#e9efff,stroke:#3659a2,color:#14284e;
    classDef evaluation fill:#fff2d7,stroke:#946015,color:#472d09;
    class catalog,scope,raw,processed,augmented,originals,combined,split corpus;
    class train,val,encoder,bundle,subset,calibrate learned;
    class real,test,internal,external,benchmark evaluation;
```

Lượt huấn luyện tận dụng dữ liệu `processed` có sẵn. Tiền xử lý ưu tiên tách vocal trên cả bài rồi cắt stem theo mốc 10 giây. Mỗi bài có **167 mẫu audio, 167 mẫu vocal và 166 mẫu melody**. Số hàng trong hình được đếm trước bước kiểm tra tensor. Sau kiểm tra cao độ, CNN dùng **10.142** mẫu train, **3.152** mẫu validation và **3.109** mẫu test nội bộ có tensor hợp lệ. [Tiền xử lý](../data/processed/pipeline.py) · [Tách vocal theo mốc](../data/processed/separation.py) · [Mã augmentation](../src/audio/composite_full.py) · [Notebook huấn luyện](train_combined.ipynb)

Đường nét đứt từ bản thu thật cung cấp danh sách bài có mẫu để chốt phạm vi 32 bài. Các tệp âm thanh đó đi vào bước test humming. Checkpoint dùng split train và validation nội bộ, còn trọng số RRF dùng 183 mẫu validation đã chọn. [Danh sách 32 bài](../configs/humming_test_tracks.txt) · [Quy tắc chia tập](prepare_splits.ipynb) · [Cấu hình benchmark trong notebook](v3/evaluate_v3.ipynb)

## 5. Kết quả và phân tích

**Top‑1** là tỷ lệ bài đúng đứng đầu. **Top‑5** là tỷ lệ bài đúng nằm trong năm vị trí đầu. **MRR** là trung bình nghịch đảo thứ hạng của bài đúng. Với bản thu có nhiều cửa sổ, notebook gộp điểm về một thứ hạng và tính mỗi bản thu một lần.

| Tập đánh giá | V2 Top‑1 | V3 Top‑1 | V2 Top‑5 | V3 Top‑5 | V2 MRR | V3 MRR |
|---|---:|---:|---:|---:|---:|---:|
| 418 bản ngân nga thật | 12,20% | **50,48%** | 32,30% | **67,70%** | 0,246 | **0,589** |
| 619 cửa sổ đủ 10 giây | 9,05% | **41,03%** | 28,27% | **61,07%** | 0,209 | **0,508** |
| 3.208 mẫu test nội bộ | 19,05% | **50,28%** | 37,78% | **67,33%** | 0,298 | **0,588** |

Hai phiên bản dùng cùng 32 bài ứng viên và 662 đoạn tham chiếu. Hàng test nội bộ tính **99 truy vấn thiếu cao độ hợp lệ** là dự đoán trượt cho cả hai phiên bản và loại đúng đoạn tham chiếu trùng nguồn. Nếu tính trên 3.109 truy vấn nội bộ đủ cao độ, V2 đạt **19,65% Top‑1**. [Kết quả theo bản thu, cửa sổ và test nội bộ](v3/evaluate_v3.ipynb)

V2 đạt **100% Top‑1 trên train** và **16,40% trên validation** sau lọc chất lượng, với quy tắc bỏ đoạn nguồn ở cả hai tập. Khoảng cách này cho thấy CNN khớp rất tốt những mẫu đã học nhưng chuyển sang đoạn nguồn mới kém. Trên bản ngân nga thật, V3 nhận đúng **211/418** bản ở hạng đầu so với **51/418** ở V2. V3 sửa được 172 bản V2 đã đoán sai và mất 12 bản V2 từng đoán đúng, tăng ròng **38,28 điểm phần trăm**. Lợi ích quan sát được trong lượt này đến từ việc dùng DTW để căn chỉnh giai điệu. [Kết quả huấn luyện V2](train_combined.ipynb) · [Đối chiếu dự đoán trên bản thu thật](v3/evaluate_v3.ipynb)

Bộ test có **392/418 bản** từ CHAD và số bản thu theo bài dao động từ **1 đến 33**. Macro Top‑1, tính mỗi bài trọng số bằng nhau, đạt **14,32% với V2** và **50,81% với V3**. Các tỷ lệ mô tả 32 bài và nguồn bản thu đã thu thập. Độ trễ trung vị cho riêng bước DTW là **13,45 ms** mỗi cửa sổ trong benchmark. Bước trích cao độ mất **629,16 ms** trung vị và là phần tốn thời gian nhất trong phép đo theo cửa sổ. [Kết quả theo bài, nguồn và thời gian xử lý](v3/evaluate_v3.ipynb)

## 6. Phạm vi triển khai

API tìm bài dùng CNN và FAISS. Cấu hình mặc định trỏ tới bundle `qbh_pitch_combined_v2` của 92 bài. Các notebook trong báo cáo dùng bundle `qbh_pitch_combined_32` và chạy nhánh DTW trong notebook V3. Khi trích dẫn kết quả, cần ghi cùng phạm vi bài ứng viên và phiên bản bundle. [Cấu hình API](../backend/config.py) · [Notebook V2](evaluate_humming_v2.ipynb) · [Notebook V3](v3/evaluate_v3.ipynb)

Các notebook đã lưu bảng kết quả trong đầu ra của từng ô. Lần chạy cục bộ đọc các bản ngân nga qua `data/test_audio/manifest_catalog.csv`, dùng bảng chia tập trong `data/splits/` và xuất số liệu chi tiết vào `data/test_audio/v2_trained32/` và `data/test_audio/v3_trained32/`.

## 7. Hướng phát triển khi thiếu bản ngân nga

Danh mục có **92 bài**, trong đó **32 bài đã có bản thu ngân nga được xác minh** và **60 bài còn thiếu**. Mục tiêu tiếp theo là mở rộng kho tìm kiếm bằng pitch gốc có sẵn, đồng thời đo riêng khả năng nhận diện các bài mà encoder chưa từng học. [Danh mục 92 bài](../data/metadata.csv) · [Danh sách 32 bài có mẫu](../configs/humming_test_tracks.txt)

1. **Mở rộng kho tham chiếu lên 92 bài.** Dùng pitch vocal trích từ bản nhạc gốc để thêm 60 bài vào nhánh DTW. Đưa cùng các đoạn này qua encoder để xây chỉ mục FAISS. Cả hai nhánh xếp hạng theo độ khớp với đoạn tham chiếu, nên có thể đưa bài mới vào kho mà chưa cần thu bản ngân nga cho bài đó. Đo lại trên 418 bản thu hiện có với 92 bài ứng viên để biết việc thêm bài gây nhiễu thứ hạng đến mức nào. [Mã tiền xử lý](../data/processed/pipeline.py) · [Mã lập chỉ mục](../backend/build_index.py) · [Mã DTW](v3/dtw.py)
2. **Huấn luyện encoder bằng các biến thể mô phỏng cách ngân nga.** Từ đường pitch vocal gốc, tạo các đoạn giai điệu đơn âm ở nhiều vị trí của bài. Áp dụng thay đổi tông, thay đổi tốc độ cục bộ, ngắt quãng và lệch cao độ nhẹ. Huấn luyện theo cặp giữa đoạn mô phỏng và đoạn gốc tương ứng để encoder học đặc trưng chung của giai điệu. Giữ mọi biến thể của cùng đoạn nguồn trong một split và theo dõi riêng kết quả trên dữ liệu mô phỏng. [Pipeline augmentation hiện tại](../src/audio/composite_augmentation.py) · [Quy tắc chia tập](prepare_splits.ipynb)
3. **Kiểm tra khả năng nhận diện bài chưa từng xuất hiện khi train.** Tạm giữ lại một nhóm trong 32 bài đã có bản thu thật. Loại toàn bộ pitch gốc và augmentation của nhóm đó khỏi dữ liệu huấn luyện và hiệu chỉnh, rồi đưa pitch gốc của chúng vào kho tham chiếu sau khi chốt mô hình. Chấm các bản thu thật với đủ 92 bài ứng viên. Báo cáo Top‑1, Top‑5 và macro Top‑1 riêng cho nhóm đã học và nhóm giữ lại. Đây là phép thử có nhãn cho tình huống thêm bài mới. Accuracy thực tế của 60 bài sẽ được đo khi có bản thu xác minh cho chúng.
4. **Thu thập dần bản ngân nga thật.** Ưu tiên 60 bài chưa có mẫu, rồi đến các bài chỉ có một hoặc hai bản. Khi có người tham gia, thu nhiều đoạn giai điệu và lưu mã người thu cùng mã phiên thu để chia tập theo người hoặc phiên. Mỗi đợt ghi nhận số bài mới có mẫu, số người thu và số bản thu theo bài. Dùng các bản thu dành riêng cho test để kiểm tra liệu thay đổi trên dữ liệu mô phỏng có cải thiện kết quả thực tế hay không.

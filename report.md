# Báo cáo làm giàu dữ liệu 30 bài hát

## Quy trình

- Dùng 30 bài đầu theo thứ tự trong `data/metadata.csv`. Mỗi bài cần 500 cặp WAV và CSV pitch, gồm 167 audio (bản phối), 167 vocal (giọng tách) và 166 melody (giai điệu tổng hợp).
- Kiểm tra tên, manifest và SHA-256 của cặp đã lưu trong `data/augmented/<track_id>/<nhóm>/`. Giữ lại các cặp đã đạt và dùng đoạn nguồn của cùng bài để bổ sung phần thiếu. Các cặp mới dùng ít nhất hai phép biến đổi khác nhau, ghi lại nguồn, thứ tự và tham số trong manifest. Tên WAV và CSV cùng số thứ tự, đầu ra không có thư mục chunk.
- Đo lại pitch bằng pYIN trên tín hiệu WAV PCM 16-bit, rồi kiểm tra bản WAV và CSV đã ghi. Mẫu đạt khi ít nhất 80% khung voiced tham chiếu khớp trong ±50 cent, sai số trung vị tối đa 25 cent, không lệch quãng tám và có tối đa 40 khung voiced thừa. So SHA-256 trong từng nhóm để loại WAV trùng.
- Khi ứng viên bị loại, thử tổ hợp khác và luân phiên đổi đoạn nguồn. Vòng bù dùng EQ nhẹ kết hợp giảm âm lượng cho audio/vocal hoặc dịch tông nhẹ kết hợp giảm âm lượng cho melody. Nếu vẫn thiếu, vòng cuối mở rộng lưới tham số và thử thêm tổ hợp nhẹ với cùng ngưỡng kiểm tra. Sau từng cặp đạt, lưu tiến độ để tiếp tục được khi chạy lại. Nhóm cạn lượt thử liên tiếp mà không tạo được cặp đạt sẽ được ghi số mẫu còn thiếu.

## Phương pháp

| Phương pháp | Cách áp dụng | Ưu điểm | Nhược điểm |
|---|---|---|---|
| Dịch cao độ | Dịch theo bán cung và cập nhật đường pitch tham chiếu | Mô phỏng cùng giai điệu ở tông khác | Dịch mạnh có thể làm đổi âm sắc hoặc sai F0 |
| Đổi tốc độ | Kéo hoặc nén thời gian, cập nhật các mốc của đường pitch | Mô phỏng hát nhanh hoặc chậm | Có thể làm méo nốt ngắn hoặc cắt đuôi khi đoạn vượt 10 giây |
| Thay đổi âm lượng | Điều chỉnh gain theo dB | Tạo chênh lệch mức thu, ít ảnh hưởng cao độ | Đa dạng hạn chế nếu mức gain gần nhau |
| Nhiễu Gaussian | Thêm nhiễu ngẫu nhiên theo SNR. Audio dùng 30–36 dB | Mô phỏng nhiễu nền với mức kiểm soát được | Có thể che nốt yếu, khác nền thu thực tế |
| Nhiễu môi trường mô phỏng | Trộn nhiễu nền có màu và biến thiên theo thời gian. Audio dùng 30–36 dB | Tạo nhiễu có phân bố tần số và cường độ đa dạng hơn | Có thể che giai điệu và khác môi trường thu thật |
| EQ mô phỏng micro | Giới hạn dải tần theo tần số cắt | Mô phỏng đáp tuyến thiết bị thu | Có thể làm yếu các hài dùng để đo F0 |
| Nén dải động | Giảm chênh lệch giữa phần lớn và nhỏ của tín hiệu | Mô phỏng đường thu có nén | Nén mạnh làm thay đổi độ nhấn và âm sắc |
| Vang phòng | Thêm các phản xạ trễ ở cường độ thấp | Mô phỏng tiếng dội khi thu trong phòng | Đuôi vang có thể sinh khung voiced thừa |
| Hạ nhạc nền cho audio | Hòa thêm vocal đã căn thời gian khi bản phối gốc khó đo pitch | Làm nổi giai điệu trong bản phối | Hạ nhiều khiến mẫu nghe gần vocal tách |
| Giảm tín hiệu ở vùng vô thanh cho melody | Làm suy giảm tín hiệu tổng hợp theo vùng voiced của đường pitch | Hạn chế pitch xuất hiện ngoài nốt | Phụ thuộc vào ranh giới nốt của pitch nguồn |

## Thống kê

Cập nhật 26-11-2026 17:23 (UTC+7). Đếm trong thư mục chính theo manifest và SHA-256.
Có **15.000** WAV và **15.000** CSV hợp lệ, còn thiếu **0** cặp. Có **30/30** bài đủ 500 cặp.

| Bài hát | Audio / 167 | Vocal / 167 | Melody / 166 | Đạt / 500 | Ứng viên bị loại | Còn thiếu |
|---|---:|---:|---:|---:|---:|---:|
| Blinding Lights | 167 | 167 | 166 | 500 | 148 | 0 |
| Shape of You | 167 | 167 | 166 | 500 | 390 | 0 |
| Sweater Weather | 167 | 167 | 166 | 500 | 195 | 0 |
| Starboy | 167 | 167 | 166 | 500 | 153 | 0 |
| As It Was | 167 | 167 | 166 | 500 | 208 | 0 |
| One Dance | 167 | 167 | 166 | 500 | 176 | 0 |
| Sunflower - Spider-Man: Into the Spider-Verse | 167 | 167 | 166 | 500 | 139 | 0 |
| Someone You Loved | 167 | 167 | 166 | 500 | 229 | 0 |
| Perfect | 167 | 167 | 166 | 500 | 228 | 0 |
| I Wanna Be Yours | 167 | 167 | 166 | 500 | 225 | 0 |
| Die With A Smile | 167 | 167 | 166 | 500 | 256 | 0 |
| BIRDS OF A FEATHER | 167 | 167 | 166 | 500 | 195 | 0 |
| Yellow | 167 | 167 | 166 | 500 | 157 | 0 |
| Believer | 167 | 167 | 166 | 500 | 508 | 0 |
| Heat Waves | 167 | 167 | 166 | 500 | 264 | 0 |
| The Night We Met | 167 | 167 | 166 | 500 | 319 | 0 |
| Riptide | 167 | 167 | 166 | 500 | 220 | 0 |
| Closer | 167 | 167 | 166 | 500 | 290 | 0 |
| lovely (with Khalid) | 167 | 167 | 166 | 500 | 237 | 0 |
| Something Just Like This | 167 | 167 | 166 | 500 | 389 | 0 |
| Every Breath You Take - Remastered 2023 | 167 | 167 | 166 | 500 | 248 | 0 |
| Iris | 167 | 167 | 166 | 500 | 267 | 0 |
| Say You Won't Let Go | 167 | 167 | 166 | 500 | 295 | 0 |
| Another Love | 167 | 167 | 166 | 500 | 256 | 0 |
| Counting Stars | 167 | 167 | 166 | 500 | 225 | 0 |
| Take Me To Church | 167 | 167 | 166 | 500 | 156 | 0 |
| Photograph | 167 | 167 | 166 | 500 | 285 | 0 |
| Viva La Vida | 167 | 167 | 166 | 500 | 315 | 0 |
| Dance Monkey | 167 | 167 | 166 | 500 | 103 | 0 |
| Locked out of Heaven | 167 | 167 | 166 | 500 | 449 | 0 |
| **Tổng** | 5.010 | 5.010 | 4.980 | **15.000** | **7.525** | **0** |

| Thống kê bổ sung | Lượt |
|---|---:|
| Lượt kiểm tra nguồn bị loại | 208 |
| Mẫu audio đã hạ nhạc nền | 4.987 |
| Mẫu melody đã giảm tín hiệu vùng vô thanh | 4.980 |

| Lý do loại ứng viên | Lượt |
|---|---:|
| Trên 40 khung voiced thừa | 3.158 |
| Lệch quãng tám | 3.060 |
| Khớp contour dưới 80% | 2.699 |
| WAV trùng checksum | 689 |
| Đổi tốc độ không giữ đủ thời lượng voiced | 374 |
| Dịch tông đưa pitch ra ngoài dải C2–C6 | 225 |
| Sai số F0 trung vị trên 25 cent hoặc thiếu pitch | 180 |
| invalid pitch frames on the encoded waveform | 4 |

Một ứng viên có thể không đạt nhiều tiêu chí.

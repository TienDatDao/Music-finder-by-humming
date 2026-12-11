"""Summarize verified augmentation output without listing sample paths."""

import tempfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .composite_store import ERRORS, MANIFEST, QUOTAS, plain_path, read_manifest, verified_files

SONG_TARGET = sum(QUOTAS.values())
REASONS = {
    "coverage_below_80_percent": "Khớp contour dưới 80%",
    "median_error_above_25_cents": "Sai số F0 trung vị trên 25 cent hoặc thiếu pitch",
    "octave_error": "Lệch quãng tám",
    "over_40_extra_voiced_frames": "Trên 40 khung voiced thừa",
    "duplicate_wav": "WAV trùng checksum",
    "no configured pitch shift keeps the contour in C2–C6": "Dịch tông đưa pitch ra ngoài dải C2–C6",
    "no configured rate preserves the required voiced duration": "Đổi tốc độ không giữ đủ thời lượng voiced",
}

METHODS = """## Quy trình

- Dùng danh sách bài của lần chạy. Mỗi bài cần 500 cặp WAV và CSV pitch, gồm 167 audio (bản phối), 167 vocal (giọng tách) và 166 melody (giai điệu tổng hợp).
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
"""


@dataclass
class DatasetStats:
    rows: dict = field(default_factory=dict)
    totals: Counter = field(default_factory=Counter)
    reasons: Counter = field(default_factory=Counter)
    issues: list = field(default_factory=list)

    @property
    def accepted(self):
        return sum(self.totals[name] for name in QUOTAS)

    @property
    def rejected(self):
        return self.totals["rejected"]


def dataset_stats(output, selection):
    stats = DatasetStats()
    for track, title in selection.items():
        row = stats.rows[track] = Counter()
        for modality in QUOTAS:
            try:
                folder = plain_path(output / track / modality)
                if not (folder / MANIFEST).is_file():
                    if folder.exists() and any(folder.iterdir()):
                        raise ValueError("Có tệp chưa được ghi trong manifest")
                    continue
                receipt = read_manifest(folder, track, modality)
                verified_files(folder, receipt, hashes=True)
                row[modality] = len(receipt["samples"])
                rejections = receipt.get("rejections", [])
                row["rejected"] += len(rejections) + receipt.get("additional_rejected", 0)
                stats.reasons.update(receipt.get("additional_reasons", {}))
                for item in rejections:
                    stats.reasons.update(item.get("qc_issues") or [item["reason"]])
                stats.totals["sources"] += len(receipt.get("source_rejections", []))
                for item in receipt["samples"]:
                    fallback = item.get("fallback", {})
                    stats.totals["guided"] += bool(fallback.get("accompaniment_attenuation_db"))
                    stats.totals["gated"] += bool(fallback.get("voicing_gate"))
            except ERRORS as exc:
                stats.issues.append(f"{title} · {modality} · {exc}")
        stats.totals.update(row)
    return stats


def table_cell(value):
    return value.replace("|", "\\|").replace("\n", " ")


def number(value):
    return f"{value:,}".replace(",", ".")


def write_report(destination, selection, stats, errors):
    checked_at = datetime.now(timezone(timedelta(hours=7))).strftime("%d-%m-%Y %H:%M (UTC+7)")
    missing = len(selection) * SONG_TARGET - stats.accepted
    completed = sum(sum(row[name] for name in QUOTAS) == SONG_TARGET for row in stats.rows.values())
    lines = [
        f"# Báo cáo làm giàu dữ liệu {len(selection)} bài hát", "",
        METHODS.rstrip(), "", "## Thống kê", "",
        f"Cập nhật {checked_at}. Đếm trong thư mục chính theo manifest và SHA-256.",
        f"Có **{number(stats.accepted)}** WAV và **{number(stats.accepted)}** CSV hợp lệ, "
        f"còn thiếu **{number(missing)}** cặp. Có **{completed}/{len(selection)}** bài đủ {SONG_TARGET} cặp.",
        "",
        "| Bài hát | Audio / 167 | Vocal / 167 | Melody / 166 | Đạt / 500 | Ứng viên bị loại | Còn thiếu |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for track, title in selection.items():
        row = stats.rows[track]
        count = sum(row[name] for name in QUOTAS)
        counts = " | ".join(str(row[name]) for name in QUOTAS)
        lines.append(f"| {table_cell(title)} | {counts} | {count} | {row['rejected']} | {SONG_TARGET - count} |")
    counts = " | ".join(number(stats.totals[name]) for name in QUOTAS)
    lines.extend([
        f"| **Tổng** | {counts} | **{number(stats.accepted)}** | **{number(stats.rejected)}** | **{number(missing)}** |",
        "",
        "| Thống kê bổ sung | Lượt |", "|---|---:|",
        f"| Lượt kiểm tra nguồn bị loại | {number(stats.totals['sources'])} |",
        f"| Mẫu audio đã hạ nhạc nền | {number(stats.totals['guided'])} |",
        f"| Mẫu melody đã giảm tín hiệu vùng vô thanh | {number(stats.totals['gated'])} |",
        "",
    ])
    if stats.reasons:
        lines.extend(["| Lý do loại ứng viên | Lượt |", "|---|---:|"])
        for reason, count in stats.reasons.most_common():
            lines.append(f"| {table_cell(REASONS.get(reason, reason))} | {number(count)} |")
        lines.extend(["", "Một ứng viên có thể không đạt nhiều tiêu chí.", ""])
    if errors or stats.issues:
        lines.extend(["| Sự cố khi xử lý hoặc kiểm tra |", "|---|"])
        for issue in dict.fromkeys([*errors, *stats.issues]):
            lines.append(f"| {table_cell(issue)} |")
        lines.append("")
    out = plain_path(destination)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".report-") as temp:
        draft = Path(temp) / out.name
        draft.write_text("\n".join(lines), encoding="utf-8")
        draft.replace(out)
    return out

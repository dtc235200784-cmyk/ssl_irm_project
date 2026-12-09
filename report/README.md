# Báo cáo Nhóm 05

| File | Nội dung |
|---|---|
| `Nhom_05_Bao_cao.docx` | Báo cáo đầy đủ, 71 trang A4: bìa, 6 trang đầu (i–vi), 64 trang nội dung |
| `Nhom_05_Bao_cao.pdf` | Bản PDF để xem nhanh (xuất bằng LibreOffice, nên công thức có thể hơi khác so với Word) |
| `Nhom_05_Suon_du_an_hoc_may.docx` | Sườn dự án đã trình bày lại |
| `src/` | Mã nguồn dựng báo cáo: các chương Markdown, script vẽ hình và mô phỏng |

## Việc còn phải làm

1. Điền thông tin bìa (trường, khoa, thành viên, lớp, giảng viên, địa điểm).
2. Chạy thí nghiệm trên GPU (`notebooks/colab_run.ipynb`), rồi điền các **ô tô vàng / khung nét đứt** ở Chương 4–5
   (Bảng 4.4, 5.4–5.8; Hình 5.4–5.6). Mỗi ô ghi rõ lấy số từ file kết quả nào.
3. Giữ ở Mục 5.6 kịch bản (Bảng 5.9) khớp với số liệu thật.
4. Trong Word: chuột phải vào mục lục, danh mục bảng, danh mục hình → **Update Field**.

Số liệu đã có trong báo cáo: kết quả chạy thử (Mục 5.1, lấy từ sườn dự án) và mô phỏng cơ chế chọn mẫu âm
(Mục 5.2, do `src/simulate.py` chạy chính các hàm trong `src/negatives.py` của repo).

## Dựng lại báo cáo

Cần `pandoc` (≥ 3.1), LibreOffice (`soffice`), `pdftotext` (Poppler), Python với `lxml`, `matplotlib`, `numpy`, `torch`.

```bash
cd report/src
python simulate.py      # mô phỏng -> figures/simulation.json, Hình 5.2, 5.3
python figures.py       # các hình minh hoạ còn lại
python build.py         # -> ../Nhom_05_Bao_cao.docx và build/report.pdf
```

`build.py` dựng hai lượt: lượt đầu xuất PDF để dò số trang của từng mục, lượt sau ghi số trang thật vào
mục lục và danh mục bảng, hình. Sửa nội dung trong `src/chapters/*.md` rồi chạy lại `build.py`.

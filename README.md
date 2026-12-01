# Đề tài 8 — Phân tích thành phần chính, SVD và xấp xỉ hạng thấp

Ứng dụng (Phần D): phát hiện bất thường của quạt điện từ tín hiệu rung đo bằng điện thoại (phyphox).

## Cấu trúc

```
notebooks/
  01_PhanA_CaiDat.ipynb      A.1–A.4: cài đặt (nguồn gốc của src/pca_core.py) + thí nghiệm
  02_PhanB_ChungMinh.ipynb   B.1–B.6: phát biểu, chứng minh, kiểm chứng số
  03_PhanC_BaiTap.ipynb      C.1–C.4: bài tập
  04_PhanD_UngDung.ipynb     D.0–D.9: dữ liệu thật, 4 mô hình, độ bền tốc độ, kiểm định ngoài CWRU, thảo luận
src/
  pca_core.py                cài đặt Phần A dùng chung (PCAMonitor, LinearAutoencoder, ...)
  partD_starter.py           đọc phyphox, đặc trưng, mô hình so sánh; --demo chạy trên tín hiệu mô phỏng
  partD.py                   quy trình Phần D trên dữ liệu thật (kiểm định chéo theo khối, độ bền tốc độ, độ trễ)
  partD_figures.py           hình Phần D -> docs/latex/img/D_*.png
  cwru.py                    kiểm định ngoài trên dữ liệu ổ lăn CWRU (tự tải về data/cwru/)
data/
  raw/Sxx_<state>_v<speed>.csv   12 phiên phyphox gốc (180 s, ~100 Hz, 3 trục)
  meta/Sxx_time.csv, Sxx_device.csv
  metadata.csv               session_id, state, speed, ngày giờ, fs, tần số quay ước lượng, MD5, ghi chú
results/
  partD/*.csv, summary.json  bảng kết quả Phần D
  cwru/*.csv                 bảng kết quả kiểm định ngoài
docs/
  HuongDan_DeTai8_ABC.pdf    hướng dẫn đọc hiểu 3 notebook đầu (kèm chứng minh LaTeX)
  DeTai8_ChuanBi_PhanD.pdf   tài liệu chuẩn bị Phần D
  latex/                     b_B1.tex … b_B6.tex, c_C1.tex, d_PhanD.tex (Phần D), hình img/
DATASHEET.md                 thẻ dữ liệu
MODEL_CARD.md                thẻ mô hình
```

## Chạy lại

```
pip install -r requirements.txt
bash run_all.sh                       # 4 notebook, khoảng 6–8 phút trên CPU; lần đầu tải ~130 MB dữ liệu CWRU
python src/partD.py                   # chỉ Phần D, in bảng ra màn hình, ghi results/partD + hình
python src/cwru.py                    # chỉ kiểm định ngoài CWRU
python src/partD_starter.py --demo    # chạy thử quy trình trên tín hiệu mô phỏng
```

## Kết quả chính Phần D (5 phần gập theo khối thời gian)

| | FAR | TPR mất cân bằng | TPR lỏng chân đế | TPR cọ xát | AUROC |
|---|---|---|---|---|---|
| PCA T²+SPE, mỗi tốc độ một mô hình | 0.051 ± 0.037 | 1.000 | 0.994 ± 0.014 | 0.938 ± 0.079 | 0.994 ± 0.005 |
| PCA T²+SPE, mô hình chung | 0.015 ± 0.013 | 1.000 | 0.430 ± 0.152 | 0.264 ± 0.226 | 0.918 ± 0.014 |

Chi tiết, so sánh 4 mô hình và thảo luận: `notebooks/04_PhanD_UngDung.ipynb`, `MODEL_CARD.md`, `docs/latex/d_PhanD.tex`.

## Quy ước tái lập

- `SEED = 42`; mọi kết quả ngẫu nhiên: trung bình ± độ lệch chuẩn trên 5 lần chạy hoặc 5 phần gập.
- Thuật toán cốt lõi tự cài bằng NumPy; `sklearn`/`scipy` để đối chiếu, lấy phân vị phân phối, và cho hai mô hình so sánh ở Phần D.
- Các ô `# [CORE]` trong notebook 1 được chép nguyên văn sang `src/pca_core.py`; ô cuối notebook 1 kiểm tra hai bản khớp nhau.
  Sửa một cài đặt thì sửa ở cả hai nơi rồi chạy lại ô kiểm tra.
- Phần D: siêu tham số chỉ chọn trên khối kiểm định; khối kiểm tra chỉ dùng một lần.

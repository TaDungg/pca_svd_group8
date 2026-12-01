# Thẻ mô hình — PCA T² + SPE phát hiện rung bất thường của quạt (Đề tài 8, Phần D)

Theo khung *Model Cards for Model Reporting* (Mitchell và cộng sự, 2019). Số liệu sinh bởi
`notebooks/04_PhanD_UngDung.ipynb` (SEED = 42) và lưu trong `results/partD/`, `results/cwru/`.

## 1. Chi tiết mô hình
- **Loại:** giám sát quá trình bằng PCA, `PCAMonitor` trong `src/pca_core.py` (Phần A.4, cài đặt bằng NumPy qua SVD).
  Học trên các cửa sổ **bình thường**. Điểm bất thường là max(T²/giới hạn F, SPE/giới hạn Jackson–Mudholkar); báo động khi
  điểm vượt **ngưỡng thực nghiệm** = phân vị 99% (α = 0,01) trên dữ liệu kiểm định bình thường.
- **Cấu hình khuyến nghị:** **mỗi tốc độ (chế độ vận hành) một mô hình**. Giữ 95–99% phương sai (chọn trên kiểm định; k ≈ 29–37
  trên 45 đặc trưng). Báo động được xác nhận khi có **3 cửa sổ liên tiếp** vượt ngưỡng.
- **Đầu vào:** cửa sổ 2 s gia tốc 3 trục ở 100 Hz → 45 đặc trưng (mỗi trục: RMS, độ nhọn, hệ số đỉnh, log năng lượng 12 dải log 2–50 Hz).
- **Mô hình so sánh:** tự mã hóa tuyến tính (Phần A.3, hạ gradient), SVM một lớp RBF, rừng cô lập (scikit-learn).
- **Phiên bản mã:** kho `TaDungg/pca_svd_group8`. **Tác giả:** nhóm Đề tài 8 — Tạ Trọng Dũng, Nguyễn Thành Đạt, Bùi Hùng Anh.

## 2. Mục đích sử dụng
- **Phù hợp:** cảnh báo sớm rung bất thường cho quạt hoặc động cơ nhỏ trong phòng thí nghiệm; minh họa giám sát bằng PCA.
- **Ngoài phạm vi:** thiết bị công nghiệp chưa thu dữ liệu bình thường riêng; mọi quyết định an toàn; chẩn đoán loại lỗi
  (mô hình chỉ báo "bất thường", không phân loại lỗi); lỗi ổ lăn giai đoạn sớm với cảm biến ~100 Hz.

## 3. Yếu tố ảnh hưởng
- **Tốc độ quay / chế độ vận hành:** yếu tố quan trọng nhất. Với tốc độ chưa có trong huấn luyện, FAR ≈ 1 (xem mục 6).
- **Vị trí và cách gắn điện thoại**, model điện thoại (tần số lấy mẫu, nhiễu), loại thiết bị, cộng hưởng của giá đỡ.
- **Ngày ghi / lần gắn lại cảm biến** (dữ liệu ghi trong ba ngày khác nhau).

## 4. Chỉ số
FAR (tỉ lệ cửa sổ bình thường bị báo động), TPR từng loại lỗi, AUROC, độ trễ phát hiện (lỗi bắt đầu → báo động xác nhận),
tỉ lệ chuỗi lỗi bị bỏ sót. Mọi chỉ số ghi dạng trung bình ± độ lệch chuẩn trên **5 phần gập theo khối thời gian**.

## 5. Dữ liệu
- **Huấn luyện / kiểm định / kiểm tra:** 12 phiên quạt (`DATASHEET.md`), chia mỗi phiên thành 5 khối 32 s. Phần gập i: kiểm tra
  = khối i, kiểm định = khối i+1, huấn luyện = 3 khối còn lại **chỉ của phiên bình thường**. Siêu tham số chọn theo AUROC trên
  khối kiểm định, gồm cả khối kiểm định của phiên lỗi; khối này không trùng khối kiểm tra.
- **Kiểm định ngoài:** CWRU Bearing Data Center, đầu dẫn động 12 kHz, 4 mức tải, lỗi IR/B/OR@6 đường kính 0,007–0,021".

## 6. Kết quả định lượng

**Quạt, 5 phần gập** (đầy đủ trong `results/partD/`):

| Cấu hình | FAR | TPR mất cân bằng | TPR lỏng chân đế | TPR cọ xát | AUROC | Độ trễ (s) |
|---|---|---|---|---|---|---|
| PCA, mỗi tốc độ một mô hình (**khuyến nghị**) | 0.051 ± 0.037 | 1.000 | 0.994 ± 0.014 | 0.938 ± 0.079 | 0.994 ± 0.005 | 4.1 ± 0.2 |
| PCA, mô hình chung, ngưỡng thực nghiệm | 0.015 ± 0.013 | 1.000 | 0.430 ± 0.152 | 0.264 ± 0.226 | 0.918 ± 0.014 | 6.6 ± 1.2 |
| PCA, mô hình chung, giới hạn lý thuyết | 0.154 ± 0.061 | 1.000 | 0.714 ± 0.034 | 0.796 ± 0.078 | — | — |
| Tự mã hóa tuyến tính, mỗi tốc độ một mô hình | 0.046 ± 0.045 | 1.000 | 0.974 ± 0.042 | 0.884 ± 0.072 | 0.993 ± 0.004 | 4.8 ± 1.1 |
| SVM một lớp, mỗi tốc độ một mô hình | 0.053 ± 0.042 | 1.000 | 0.890 ± 0.131 | 0.778 ± 0.079 | 0.983 ± 0.009 | 4.3 ± 0.4 |
| Rừng cô lập, mỗi tốc độ một mô hình | 0.066 ± 0.059 | 1.000 | 0.366 ± 0.115 | 0.389 ± 0.140 | 0.882 ± 0.040 | 5.9 ± 1.5 |

Với quy tắc 3 cửa sổ liên tiếp, mô hình chung không còn báo động giả nào được xác nhận trên khối kiểm tra.

**Độ bền theo tốc độ** (PCA, FAR khi tốc độ kiểm tra **chưa có** trong huấn luyện): tốc độ 1: 1.000, tốc độ 2: 0.978, tốc độ 3: 0.109.
Đặc trưng theo bậc của tần số quay không cải thiện được.

**CWRU** (PCA, siêu tham số mặc định): 12 kHz — FAR 0.021 ± 0.007, TPR 1.000; tải chưa thấy — FAR 1.000;
hạ xuống 400 Hz — TPR 0.872 ± 0.081; hạ xuống 100 Hz — TPR 0.669 ± 0.396, FAR 0.112 ± 0.116.

## 7. Cân nhắc đạo đức và rủi ro
- **Báo động giả** làm người vận hành mất niềm tin rồi bỏ qua cảnh báo. Giới hạn lý thuyết cho FAR gấp ~15 lần mục tiêu, nên phải
  dùng ngưỡng thực nghiệm và quy tắc 3 cửa sổ liên tiếp.
- **Bỏ sót lỗi** có thể dẫn tới hỏng thiết bị: lỗi nhẹ (cọ xát) có TPR theo cửa sổ < 1 và độ trễ dao động.
- Mô hình **không thay thế** kiểm tra an toàn điện hay cơ khí. Dữ liệu không chứa thông tin cá nhân.

## 8. Lưu ý và khuyến nghị
- **Hiệu chỉnh lại** (học lại trên dữ liệu bình thường, đặt lại ngưỡng) mỗi khi đổi thiết bị, điện thoại, vị trí gắn hoặc
  thêm chế độ vận hành mới. Cần dữ liệu bình thường cho **mọi** tốc độ sẽ gặp.
- Mỗi điều kiện chỉ có một phiên 3 phút, nên kết quả trên là **cận trên lạc quan**. Cần đánh giá lại trên các phiên ghi độc lập
  trước khi tin vào FAR/TPR.
- Dùng biểu đồ đóng góp SPE (notebook 04, mục D.4) để biết trục/dải tần nào bất thường khi có báo động.

# Thẻ dữ liệu — Rung quạt điện gia dụng đo bằng điện thoại (Đề tài 8, Phần D)

Theo khung *Datasheets for Datasets* (Gebru và cộng sự, 2021). Các ô **[cần điền]** là thông tin nhóm phải bổ sung.
Không suy đoán được chúng từ file dữ liệu.

## 1. Động cơ
- **Mục đích:** xây dựng tập dữ liệu nhỏ, có kiểm soát để đánh giá phát hiện bất thường cho thiết bị quay khi chỉ học trên
  dữ liệu bình thường (PCA với T² và SPE, so với tự mã hóa tuyến tính, SVM một lớp, rừng cô lập). Đây là bài tập lớn môn học.
- **Người tạo:** nhóm Đề tài 8, Khoa Đào tạo quốc tế, Trường Đại học Giao thông Vận tải — Tạ Trọng Dũng (232630979), Nguyễn Thành Đạt (232600983), Bùi Hùng Anh (232600967).
- **Tài trợ:** không có.

## 2. Thành phần
- **12 phiên ghi**, mỗi phiên 180 s, gia tốc 3 trục, tần số lấy mẫu thực tế 99,86–99,87 Hz (~17 976 mẫu/phiên).
- Mỗi dòng của file thô gồm: thời gian (s), gia tốc x, y, z (m/s², đã loại trọng lực), độ lớn gia tốc tuyệt đối.
- **Nhãn** (`state`, `speed` trong `data/metadata.csv`) được gán theo **cấu hình đã đặt** trước khi ghi, không phải do người
  xem tín hiệu rồi phán đoán.

| | Tốc độ 1 | Tốc độ 2 | Tốc độ 3 |
|---|---|---|---|
| bình thường | S01 | S08 | S02 |
| mất cân bằng | S03 | S04 | S05 |
| lỏng chân đế | S06 | S12 | S07 |
| cọ xát | S09 | S10 | S11 |

- **Sau tiền xử lý** (cửa sổ 2 s, bước 1 s, 5 khối/phiên): 1830 cửa sổ × 45 đặc trưng; xem `notebooks/04_PhanD_UngDung.ipynb`.
- **Dữ liệu thiếu hoặc lỗi:**
  - Bản xuất đầu tiên của thư mục `Số 2 lỏng chân đế` **trùng từng byte** với `Số 3 lỏng chân đế` (MD5 `b41a6766a36a…`, cùng giờ
    bắt đầu 23:09:33 ngày 26/11) nên chỉ giữ một bản (S07, tốc độ 3). Phiên *lỏng chân đế – tốc độ 2* được **ghi lại ngày 01/12/2026
    lúc 21:54** (S12, MD5 `c0f1681c3445…`). Tần số quay ước lượng của S12 là 18,3 Hz (gần bình thường tốc độ 2: 18,0 Hz), của S07 là
    19,9 Hz (gần bình thường tốc độ 3: 19,4 Hz), xác nhận cách gán tốc độ.
  - Thư mục `số 2 bihf thường` là lỗi gõ của "số 2 bình thường".
- **Thông tin cá nhân:** không có. Dữ liệu chỉ là gia tốc của thiết bị; file `meta/device.csv` ghi model điện thoại và phiên bản
  hệ điều hành, không ghi định danh người dùng.

## 3. Quy trình thu thập
- **Thiết bị:** quạt điện gia dụng 3 nấc tốc độ. Hãng/model: **[cần điền]**; số cánh: **[cần điền]**; quạt bàn/đứng/treo tường: **[cần điền]**.
- **Cảm biến:** iPhone (`deviceModel = iPhone17,2`, iOS 27.2.1), ứng dụng phyphox 1.2.1 (build 17929), thí nghiệm
  *Acceleration without g*, ở tần số cao nhất ứng dụng cho phép (~100 Hz trên máy này).
- **Vị trí và cách gắn:** **[cần điền: gắn ở đâu trên thân quạt, bằng gì (băng dính / dây rút / giá kẹp), hướng các trục x, y, z]**.
- **Cách tạo lỗi** (mọi thay đổi thực hiện khi quạt đã ngắt điện):
  - mất cân bằng: gắn khối lượng nhỏ lên một cánh — **[cần điền: vật gì, khối lượng, vị trí trên cánh]**;
  - lỏng chân đế: **[cần điền: nới vít / kê lệch chân đế…]**;
  - cọ xát: **[cần điền: vật gì chạm nhẹ vào bộ phận quay, ở đâu]**.
- **Thời gian:** 26/11/2026, 22:12–23:12 (bình thường tốc độ 1, 3; mất cân bằng; lỏng chân đế tốc độ 1, 3); 29/11/2026, 21:13–21:29
  (bình thường tốc độ 2; cọ xát); 01/12/2026, 21:54 (lỏng chân đế tốc độ 2). Giờ bắt đầu từng phiên có trong `data/metadata.csv`
  và `data/meta/Sxx_time.csv`. Giữa các ngày điện thoại có thể đã được gắn lại, nên đây là một biến gây nhiễu.
- **Môi trường:** **[cần điền: trong nhà, mặt kê (bàn gỗ / sàn), nhiệt độ phòng]**.
- **An toàn:** đã tuân thủ 3 quy tắc của đề: chỉ đổi cấu hình khi đã ngắt điện, giữ nguyên lồng bảo vệ, không đưa tay/vật vào
  vùng cánh quay khi quạt chạy — **[cần xác nhận + đính kèm ảnh bố trí thí nghiệm không có mặt người]**.

## 4. Tiền xử lý
- File thô của phyphox được giữ **nguyên vẹn** trong `data/raw/` (chỉ đổi tên theo quy ước `Sxx_<state>_v<speed>.csv`), kèm
  `data/meta/Sxx_time.csv` và `Sxx_device.csv`. MD5 của từng file nằm trong `metadata.csv`.
- Tiền xử lý chỉ thực hiện trong mã (`src/partD.py`): nội suy về 100 Hz, bỏ 10 s đầu và cuối, cửa sổ 2 s bước 1 s, đặc trưng
  RMS, độ nhọn, hệ số đỉnh và log năng lượng 12 dải tần (2–50 Hz) cho mỗi trục.
- Cột phái sinh trong `metadata.csv`: `fs_hz` (tần số lấy mẫu ước lượng), `f_rot_hz` (đỉnh phổ trong 8–25 Hz ≈ tần số quay),
  `rms_xyz`.

## 5. Mục đích sử dụng
- **Phù hợp:** nghiên cứu và giảng dạy về phát hiện bất thường, giám sát quá trình bằng PCA, so sánh mô hình một lớp trong
  điều kiện phòng thí nghiệm.
- **Không phù hợp:** kết luận về độ an toàn của quạt hoặc thiết bị thật; huấn luyện mô hình triển khai cho thiết bị khác mà
  không thu thập lại dữ liệu bình thường.

## 6. Phân phối
- Lưu trong kho Git của nhóm (`data/`), kích thước ~15 MB. Giấy phép: **[cần điền, gợi ý CC BY 4.0]**.
- Dữ liệu CWRU dùng để kiểm định ngoài **không** nằm trong kho; `src/cwru.py` tải về `data/cwru/` (đã đưa vào `.gitignore`).
  Bản quyền thuộc Case Western Reserve University Bearing Data Center.

## 7. Bảo trì
- Liên hệ: Tạ Trọng Dũng (trongdung.work@gmail.com). Báo lỗi qua issue của kho GitHub `TaDungg/pca_svd_group8`.
- Khi thêm phiên mới: chép file vào `data/raw/`, thêm dòng vào `metadata.csv` với `session_id` mới, rồi chạy lại notebook 04.

## 8. Hạn chế
- Một quạt, một điện thoại, một vị trí gắn; mỗi điều kiện chỉ có **một** phiên 3 phút (không đánh giá được theo phiên độc lập).
- Ba ngày ghi khác nhau; ở tốc độ 2, phiên bình thường và phiên lỏng chân đế ghi khác ngày.
- Lỗi là **mô phỏng**, ở một mức độ duy nhất; không có phiên chuyển tiếp từ bình thường sang lỗi.
- Tần số lấy mẫu ~100 Hz: chỉ quan sát được 0–50 Hz; bậc 3× tần số quay trở lên bị chồng phổ ở tốc độ 2–3.
- Phiên bình thường tốc độ 1 có cộng hưởng 40–45 Hz mạnh (RMS trục x lớn gấp ~4,7 lần bình thường tốc độ 3).

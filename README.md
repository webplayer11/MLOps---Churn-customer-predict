# Hướng dẫn sử dụng hệ thống Telco Churn MLOps Demo

Tài liệu này mô tả vai trò và cách sử dụng các tệp trong thư mục `Demo` để chạy luồng dự đoán khách hàng rời bỏ (Telco Churn), giám sát data drift (PSI), đối chiếu nhãn thực tế và tự động huấn luyện lại (retrain) giữa **Windows App** và **Google Colab** qua **Google Drive**.

---

## 1. Tổng quan các tệp và thư mục

| Thành phần | Vai trò | Chạy ở đâu |
| --- | --- | --- |
| `Telco_Churn_Local.ipynb` | Huấn luyện, kiểm thử và **đóng gói/phát hành model** (`model.joblib`, `manifest.json`). Hỗ trợ 4 chế độ `MODE`: `TRAIN`, `DEMO`, `SCORE`, `EVALUATE`. | Google Colab hoặc máy local |
| `Telco_Churn_Monitoring_Demo_Colab.ipynb` | **Backend xử lý yêu cầu** chạy liên tục: nạp model đã phát hành, chấm điểm lô mới, tính PSI drift, 6 kịch bản giữ chân (`S0`–`S5`), đối chiếu nhãn, retrain ứng viên và đóng gói `.zip`. | Google Colab |
| `desktop_app.py` | **Ứng dụng giao diện Windows (Tkinter)**: gửi tệp CSV lên Google Drive, theo dõi trạng thái xử lý và hiển thị kết quả dự đoán, drift (PSI), đánh giá model, tải kết quả `.zip`. | Windows |
| `Mo_Demo.cmd` | Tệp khởi chạy nhanh `desktop_app.py` trên Windows (ưu tiên môi trường `..\Mlops\.venv\Scripts\python.exe`, nếu không có sẽ dùng `py -3`). | Windows |
| `app_test_batches/` | Bộ dữ liệu mẫu gồm 3 kỳ (`2026-12-10`, `2026-12-11`, `2026-12-12`) để kiểm thử chấm lô và đối chiếu nhãn nhiều kỳ. | Dùng với `desktop_app.py` |

### Chi tiết dữ liệu mẫu trong `app_test_batches/`
- `predict_2026-12-10.csv`, `predict_2026-12-11.csv`, `predict_2026-12-12.csv`: CSV hồ sơ khách hàng đầu vào (gồm `customerID` và các thuộc tính thuê bao/dịch vụ), dùng cho mục **1. Chấm lô mới**.
- `labels_2026-12-10.csv`, `labels_2026-12-11.csv`, `labels_2026-12-12.csv`: CSV nhãn thực tế gồm 3 cột `customerID,as_of,Churn`, dùng cho mục **2. Đối chiếu kết quả thực tế**.

---

## 2. Cấu trúc thư mục dùng chung trên Google Drive (`My Drive/Mlops`)

Hai phía Windows và Colab giao tiếp qua thư mục `My Drive/Mlops`:

- `My Drive/Mlops/input/`: chứa dữ liệu huấn luyện gốc `WA_Fn-UseC_-Telco-Customer-Churn.csv` (và `data_split.csv` ở `My Drive/Mlops/` nếu dùng chia tập cố định).
- `My Drive/Mlops/models/<RELEASE>/`: chứa gói model đã phát hành (`model.joblib`, `manifest.json`). Tệp `models/active_release.json` xác định model đang hoạt động.
- `My Drive/Mlops/demo_jobs/`: hàng đợi trao đổi giữa `desktop_app.py` và Colab (`worker.json`, cùng từng thư mục `<job_id>/` chứa `input.csv`, `request.json`, `status.json`, `result.zip`).
- `My Drive/Mlops/runs/<RELEASE>/<AS_OF>/`: lưu kết quả của từng kỳ (`predictions.csv`, `alerts.csv`, `drift.csv`, `scenarios.csv`, `scenario_customers.csv`, `run.json`, `report.md`, `evaluations/`).
- `My Drive/Mlops/manual_reviews/`: lưu kết quả và biểu đồ khi chạy `MODE = "TRAIN"` trong `Telco_Churn_Local.ipynb`.

---

## 3. Quy trình cài đặt và chạy từ đầu

### Bước 1: Chuẩn bị và phát hành gói model (`Telco_Churn_Local.ipynb`)
Nếu trong `My Drive/Mlops/models/` **chưa có** gói model phù hợp với môi trường Colab hiện tại:

1. Tải `WA_Fn-UseC_-Telco-Customer-Churn.csv` lên `My Drive/Mlops/input/`.
2. Tải `Telco_Churn_Local.ipynb` lên Google Colab (khuyến nghị bật **Runtime -> Change runtime type -> GPU**).
3. Sửa biến `MODE`:
   - Đặt `MODE = "TRAIN"` rồi **Run all** nếu muốn huấn luyện và xem báo cáo đánh giá trong `manual_reviews/`.
   - Đặt `MODE = "DEMO"` rồi **Run all** để kiểm thử trên tập test và **xuất gói model** (`model.joblib`, `manifest.json`) vào `My Drive/Mlops/models/<RELEASE>/` (ví dụ `lightgbm16-v1-gpu` hoặc `lightgbm16-v1`).

> **Lưu ý:** Gói model được phát hành trên môi trường nào sẽ ghi lại phiên bản thư viện (`lightgbm`, `scikit-learn`, `pandas`, `numpy`, `scipy`, `joblib`) vào `manifest.json`. Khi chạy demo trên Colab, nên phát hành gói bằng `Telco_Churn_Local.ipynb` ngay trên Colab để khớp hoàn toàn thư viện.

---

### Bước 2: Kết nối Google Drive với máy Windows
1. Cài đặt và mở **Google Drive for desktop** trên Windows.
2. Đăng nhập **đúng cùng tài khoản Google** mà bạn dùng trên Google Colab.
3. Mở **File Explorer -> This PC**, kiểm tra đã xuất hiện ổ ảo Google Drive (thường là `G:\`) và có thư mục `G:\My Drive\Mlops` (hoặc `G:\Drive của tôi\Mlops`).

---

### Bước 3: Khởi động backend trên Google Colab (`Telco_Churn_Monitoring_Demo_Colab.ipynb`)
1. Tải `Telco_Churn_Monitoring_Demo_Colab.ipynb` lên Google Colab.
2. (Tùy chọn) Bật **Runtime -> Change runtime type -> GPU** để tăng tốc khi hệ thống thực hiện retrain.
3. Chọn **Runtime -> Run all** và cấp quyền truy cập Google Drive.
4. Khi ô số 4 chạy và in ra dòng:
   ```text
   Đang chờ ứng dụng Windows tại /content/drive/MyDrive/Mlops/demo_jobs
   ```
   **Giữ nguyên ô đó đang chạy** trong suốt thời gian sử dụng ứng dụng Windows.

---

### Bước 4: Mở ứng dụng Windows (`Mo_Demo.cmd` hoặc `desktop_app.py`)
- **Cách 1:** Nhấp đúp hoặc chạy `Mo_Demo.cmd`.
- **Cách 2 (dòng lệnh):**
  ```powershell
  python desktop_app.py "G:\My Drive\Mlops"
  ```
  (Hoặc đặt biến môi trường `TELCO_DRIVE_ROOT` trỏ tới `G:\My Drive\Mlops`.)

Trên giao diện ứng dụng:
1. Ở mục **Thư mục Drive**, bấm **Chọn thư mục** và chọn đúng **`G:/My Drive/Mlops`** (không chọn vào thư mục con `models`).
2. Chờ Google Drive đồng bộ tệp `demo_jobs/worker.json`. Khi kết nối thành công, dòng trạng thái sẽ hiện:
   `Colab đang chạy · Model <tên model> · Ưu tiên retrain: ...`

---

## 4. Hướng dẫn thao tác trên `desktop_app.py` (kèm dữ liệu mẫu)

Bạn có thể thử toàn bộ vòng đời giám sát & retrain bằng 3 cặp tệp trong `app_test_batches/` theo đúng thứ tự ngày `2026-12-10` -> `2026-12-11` -> `2026-12-12`:

### 4.1. Chấm lô mới (Dự đoán & kiểm tra drift)
1. Trong khung **1. Chấm lô mới**, ở dòng **Khách hàng**, bấm **Chọn CSV** và chọn ví dụ `app_test_batches/predict_2026-12-10.csv`.
2. Ở dòng **Ngày chốt**, nhập đúng ngày tương ứng `2026-12-10` (định dạng `YYYY-MM-DD`).
3. Bấm **Dự đoán & kiểm tra drift**.
4. Khi Colab xử lý xong, xem kết quả ở hai tab:
   - **Dự đoán**: hiển thị `Mã khách`, `Rủi ro`, `Cảnh báo`, `Kịch bản` tối ưu (`S0`–`S5`) và xác suất `Sau mô phỏng`.
   - **Drift (PSI)**: hiển thị chỉ số `PSI` từng đặc trưng/điểm số, `Giá trị mới` (unseen) và cột `Cảnh báo` (khi `PSI > 0.20`).

### 4.2. Đối chiếu kết quả thực tế & kích hoạt retrain
1. Trong khung **2. Đối chiếu kết quả thực tế**, ở dòng **Nhãn churn**, bấm **Chọn CSV** và chọn `app_test_batches/labels_2026-12-10.csv`.
2. Ở dòng **Lô đã chấm**, chọn lô `2026-12-10 · <release>` từ danh sách thả xuống.
3. Bấm **Đối chiếu nhãn**.
4. Xem kết quả ở tab **Đánh giá model** (độ phủ nhãn, `AP`, `Recall`, quyết định hệ thống và thông tin so sánh model ứng viên nếu có retrain).

#### Khi nào hệ thống tự động train lại (retrain)?
- Cảnh báo **PSI drift** khi chấm lô mới chỉ dùng để cảnh báo dữ liệu dịch chuyển, **chưa tự train lại** vì chưa có nhãn thực tế.
- Hệ thống chỉ kích hoạt retrain khi **Đối chiếu nhãn** thỏa đồng thời các điều kiện:
  1. Lô đối chiếu thuộc **model đang hoạt động** (`active_release`).
  2. Đạt điều kiện đánh giá: độ phủ nhãn `100%` (`min_coverage = 1.0`), có tối thiểu `50` ca `Churn = Yes` (`min_positive = 50`) và có đủ cả hai lớp `Yes`/`No`.
  3. Hiệu năng giảm vượt ngưỡng so với baseline của model (`recall` giảm quá `0.05` hoặc `AP` giảm quá `0.05`).
  4. Có **ít nhất 2 kỳ vận hành đã đối chiếu nhãn đạt chuẩn** tách biệt theo thời gian (các kỳ trước + dữ liệu gốc `input/WA_Fn-UseC_-Telco-Customer-Churn.csv` nếu có dùng để train ứng viên; kỳ mới nhất làm tập kiểm định theo thời gian `holdout_as_of`).
- Trên kỳ kiểm định mới nhất, model ứng viên (ví dụ `lightgbm16-v2-gpu`) phải đạt `AP >= AP_hiện_tại` và `Recall >= Recall_hiện_tại` (trong đó ít nhất một chỉ số cao hơn hẳn) thì mới được phát hành và kích hoạt vào `models/active_release.json`.

### 4.3. Tải tệp kết quả
- Sau khi Colab hoàn tất và Drive đồng bộ xong `result.zip`, nút **Tải kết quả (.zip)** sẽ sáng lên; bấm để lưu tệp (mặc định `telco_ket_qua.zip`).

---

## 5. Xử lý sự cố thường gặp

- **Colab báo `Môi trường chưa khớp manifest.json`:** Phiên bản thư viện trên Colab khác với lúc đóng gói model. Hãy phát hành lại gói model bằng `Telco_Churn_Local.ipynb` (`MODE = "DEMO"`) trực tiếp trên Colab, hoặc cài đúng phiên bản thư viện ghi trong `manifest.json` rồi **Restart session**.
- **Không thấy ổ `G:\` trên Windows:** Kiểm tra **Google Drive for desktop** đã chạy và đăng nhập đúng tài khoản chưa. Nếu bị kẹt tiến trình cũ, thoát hẳn (Quit hoặc End task `GoogleDriveFS` trong Task Manager) rồi mở lại Google Drive.
- **Colab đang chạy ô cuối nhưng app vẫn báo đang chờ:**
  - Kiểm tra ô **Thư mục Drive** trên app phải là `G:/My Drive/Mlops` (không phải `G:/My Drive/Mlops/models`).
  - Kiểm tra Drive for desktop có đang tạm dừng đồng bộ (*Paused*) không; app chấp nhận tín hiệu `worker.json` trong vòng `180` giây (Colab cập nhật mỗi `25` giây hoặc sau mỗi lô).
- **Colab bị ngắt kết nối giữa chừng:** Kết nối lại Colab và chọn **Run all**; các lô chưa xử lý xong trong `demo_jobs/` sẽ được tự động tiếp tục.

# Telco Churn MLOps trên Windows

Ứng dụng chạy dự đoán, tính PSI, đối chiếu nhãn và huấn luyện lại LightGBM trên máy. Khi mở app, bộ xử lý nền tự khởi động và dùng thư mục `Mlops` bên cạnh `Demo`.

## Khởi tạo từ CSV lịch sử

1. Mở `Mo_Demo.cmd`. Khi bàn giao mới, chọn thư mục dữ liệu `Mlops` đang trống bằng nút **Chọn thư mục**. Khi dùng VPS, kết nối app tới API đã khởi động trên volume trống.
2. Khi app báo **Chưa có mô hình gốc**, chọn hoặc kéo thả CSV lịch sử có `customerID`, đủ 16 đặc trưng Telco và `Churn` nhận `Yes` hoặc `No`. Bấm **Khởi tạo mô hình gốc**. CSV `labels_*.csv` ba cột dùng ở bước đối chiếu nhãn.
3. Worker lọc khách Internet, yêu cầu ít nhất 200 dòng hợp lệ với tối thiểu 20 dòng mỗi lớp, rồi huấn luyện LightGBM trên CPU. Tập Train, Validation và Test được chia phân tầng theo `Churn` theo tỷ lệ 60/20/20 với seed 42. Ngưỡng dự đoán tối đa F1 trên Validation. AP và Recall trên Test mặc định phải đạt 0,50 và model phải dự đoán cả hai lớp.
4. Khi job hoàn tất, app hiển thị baseline và phiên bản mới, rồi mở mục **Chấm lô mới**. ZIP khởi tạo có `report.md`, `baseline.csv` và `manifest.json`. Dữ liệu lịch sử được lưu vào `input/WA_Fn-UseC_-Telco-Customer-Churn.csv`. Worker local cập nhật `active_release.json`, còn worker VPS gắn alias `champion` trong MLflow.

Có thể dùng CSV huấn luyện đi kèm `Mlops/input/` làm nguồn để thử trên một thư mục dữ liệu trống. Đặt `TELCO_INIT_MIN_TEST_AP` và `TELCO_INIT_MIN_TEST_RECALL` trong môi trường của worker hoặc `.env` của Compose để thay ngưỡng chất lượng. [Định dạng CSV và cách gửi qua API](docs/API_LOCAL.md)

## Chạy demo

1. Mở [Mo_Demo.cmd](Mo_Demo.cmd). Tệp này ưu tiên Python trong `Mlops/.venv`. Nếu cần tạo môi trường mới, mở PowerShell ở thư mục gốc của dự án và chạy:

   ```powershell
   py -3.13 -m venv Mlops\.venv
   .\Mlops\.venv\Scripts\python.exe -m pip install -r .\Mlops\requirements.txt
   ```

2. Chờ dòng trạng thái **Đang chạy trên máy** và tên phiên bản model. Dùng nút **Chọn thư mục** nếu dữ liệu và model nằm trong một thư mục `Mlops` khác. Có thể dùng `TELCO_ROOT` hoặc truyền đường dẫn thư mục làm đối số cho `Mo_Demo.cmd`.
3. Ở mục **Chấm lô mới**, chọn một tệp `predict_*.csv` trong [app_test_batches](app_test_batches) (hoặc giải nén từ [app_test_batches.zip](samples/app_test_batches.zip)), kiểm tra ngày chốt và bấm **Dự đoán & kiểm tra drift**. Tab **Dự đoán** hiển thị khách theo điểm churn, cảnh báo và kịch bản. Tab **Drift (PSI)** hiển thị PSI, giá trị mới và cảnh báo.
4. Ở mục **Đối chiếu kết quả thực tế**, chọn đúng kỳ đã chấm và tệp `labels_*.csv` đi kèm. Cột `as_of` trong tệp nhãn phải trùng ngày chốt của lô đã chấm. Cặp tệp mang tên `2026-12-12` dùng ngày chốt **2026-12-09**. Hai cặp còn lại dùng ngày trong tên tệp.
5. Bấm **Tải kết quả (.zip)** để lưu ở thư mục bạn chọn. Mở `predictions.csv` để xem toàn bộ dự đoán và `report.md` để đọc tóm tắt.

## Dữ liệu và kết quả

| Đường dẫn trong `Mlops/` | Nội dung |
| --- | --- |
| `input/` | CSV huấn luyện. Tệp `data_split.csv` ở thư mục gốc lưu cách chia tập cố định của bộ Telco gốc. |
| `models/<RELEASE>/` | `model.joblib`, `manifest.json`, baseline và kết quả kiểm định ứng viên nếu có. `models/active_release.json` trỏ đến phiên bản đang hoạt động. |
| `demo_jobs/<JOB_ID>/` | Bản sao CSV đầu vào, yêu cầu xử lý, trạng thái và `result.zip` của một lần gửi. |
| `runs/<RELEASE>/<AS_OF>/` | Dự đoán, cảnh báo, đặc trưng đã chuẩn hóa, PSI, kịch bản và báo cáo của từng kỳ. Khi có nhãn, thư mục lưu thêm nhãn đã ghép và `evaluations/` chứa kết quả đánh giá. |
| `manual_reviews/` | Tham số, kết quả kiểm thử và biểu đồ khi chạy notebook huấn luyện. |

## Gói model có sẵn và worker riêng

- Với một gói model local đã phát hành, đặt tên thư mục release vào trường `active_release` của `models/active_release.json` để chọn phiên bản phục vụ. Notebook nghiên cứu nằm ở `../Mlops/Telco_Churn_Local.ipynb` trong workspace.
- Có thể chạy worker độc lập để xử lý hàng đợi khi đóng giao diện:

  ```powershell
  .\Mlops\.venv\Scripts\python.exe -X utf8 .\Demo\src\local_worker.py
  ```

  Dùng đối số đường dẫn để chọn thư mục dữ liệu khác. Với một thư mục dữ liệu, chỉ một worker xử lý hàng đợi tại một thời điểm. Worker hoàn tất lô đang xử lý khi đóng app bình thường. Các lô đang chờ tiếp tục chạy khi một worker mở lại.

## Điều kiện huấn luyện lại

PSI tạo cảnh báo ngay sau khi chấm. Khi đối chiếu nhãn, hệ thống yêu cầu độ phủ 100%, đủ hai lớp và tối thiểu 50 ca churn. Nếu AP hoặc Recall giảm hơn 0,05 so với baseline và có ít nhất hai kỳ đủ điều kiện, LightGBM huấn luyện lại trên CPU. Kỳ mới nhất được giữ riêng để so ứng viên với model đang dùng. Ứng viên chỉ được kích hoạt khi cả AP và Recall đều bằng hoặc cao hơn, với ít nhất một chỉ số tăng.

Xem [luồng xử lý](docs/Pipeline_MLOps.md), [mã worker](src/local_worker.py) và [mã giao diện](src/desktop_app.py).

## API batch local

Xem [hướng dẫn chạy và kiểm thử API](docs/API_LOCAL.md) để gửi CSV qua HTTP, theo dõi job, chọn lô đã chấm và tải ZIP.

Xem [hướng dẫn chạy MLOps local](docs/MLOPS_LOCAL.md) để dùng ZenML, MLflow Registry và báo cáo Evidently.

## Triển khai VPS

[Runbook VPS](docs/RUNBOOK_VPS.md) hướng dẫn chạy Docker Compose, khởi tạo champion và nối Cloudflare, R2, DVC và Jenkins. Để mở app Windows ở chế độ VPS, đặt `TELCO_API_URL` cùng biến xác thực cho phiên rồi chạy `Mo_Demo.cmd`. Khi bỏ URL, app dùng thư mục dữ liệu local.

Xem [báo cáo bàn giao](docs/DEPLOYMENT_REPORT.md) để đối chiếu các phép thử đã chạy và các hạng mục cần xác minh trên tài khoản thật.

## Cấu trúc thư mục

| Thư mục / Tệp | Nội dung |
| --- | --- |
| `src/` | Mã nguồn ứng dụng Windows, FastAPI, worker, ZenML, MLflow và Evidently |
| `tests/` | Bộ kiểm thử tự động (`smoke_api.py`, `smoke_mlops.py`, `smoke_init_train.py`, `smoke_deploy.py`, `ci_fixture.py`) |
| `deploy/` | `Dockerfile`, các tệp `compose*.yaml`, `nginx.conf`, `.env.example`, `requirements-api.txt`, `jenkins_release.sh` |
| `docs/` | Tài liệu hướng dẫn (`*.md`) và sơ đồ kiến trúc (`.drawio`, `.png`) |
| `notebooks/` | Notebook lưu trữ (`Telco_Churn_Monitoring_Demo_Colab.ipynb`) |
| `samples/` | Dữ liệu mẫu kiểm thử (`app_test_batches.zip`) |

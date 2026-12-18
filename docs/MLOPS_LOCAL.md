# Kiểm thử MLOps với ZenML, MLflow và Evidently

Worker có chế độ `--mlops` để chạy ba pipeline ZenML. Pipeline khởi tạo dùng CSV lịch sử có nhãn để tạo bản `champion` đầu tiên. Pipeline chấm lô lấy champion từ MLflow Registry và tạo báo cáo chất lượng dữ liệu cùng drift bằng Evidently. Pipeline đối chiếu ghi đánh giá, huấn luyện và phát hành ứng viên khi đạt cổng chất lượng. Các pipeline và các bước đọc hoặc ghi trạng thái đều tắt cache ZenML.

## Chuẩn bị môi trường

Cài `uv` phiên bản `0.13.17` và chạy từ `Demo`. `.python-version` chọn Python 3.12 mặc định. Nếu dùng Python 3.13 trên Windows, thêm `--python 3.13` vào cả `uv sync` và `uv run`. [Cách dùng tệp khóa của uv](https://docs.astral.sh/uv/concepts/projects/sync/)

```powershell
uv --version
uv lock --check
uv sync --locked
```

Đặt `TELCO_ROOT` tới một thư mục pilot đã tạo. Với thư mục trống, khởi động API và worker, rồi gửi `init_train` từ app hoặc API để lưu CSV lịch sử và tạo champion. Có thể chọn thư mục pilot riêng cho mỗi lần thử.

## Khởi tạo và kiểm tra champion

Khi `MLFLOW_TRACKING_URI` để trống, công cụ dùng SQLite và artifact cục bộ trong `TELCO_ROOT/mlflow/`. Khi kết nối server riêng, đặt `MLFLOW_TRACKING_URI` cho worker và lệnh Registry cùng trỏ vào server đó. `TELCO_MLFLOW_MODEL` mặc định là `telco-churn`. [MLflow Model Registry và alias](https://mlflow.org/docs/latest/ml/model-registry/workflow/)

```powershell
$env:PYTHONPATH = (Resolve-Path -LiteralPath 'src').Path
uv run --locked python -m mlops_registry status
```

Kết quả `status` gồm số phiên bản MLflow, tên release và mã run đã đăng ký. Để nhập lại bundle tin cậy, chép release vào `models/` cùng CSV tham chiếu vào `input/`, rồi chạy `uv run --locked python -m mlops_registry seed lightgbm16-v1`. Worker kiểm tra phiên bản thư viện theo manifest khi nạp gói.

## Chạy và xem kết quả

Mở API và worker trong hai terminal dùng cùng giá trị `TELCO_ROOT`. Xem [hợp đồng HTTP](API_LOCAL.md) để gửi CSV và tải ZIP.

```powershell
uv run --locked uvicorn api:create_app --app-dir src --factory --host 127.0.0.1 --port 8000
```

```powershell
$env:ZENML_CONFIG_PATH = Join-Path $env:TELCO_ROOT 'zenml'
uv run --locked python -X utf8 src\local_worker.py --mlops
```

`GET /healthz` báo tên release và số phiên bản đang phục vụ. `GET /v1/runs` và `manifest.json` của mỗi job lưu phiên bản thực sự dùng cho lô đó. Manifest còn ghi mã run ZenML, mã run MLflow và SHA-256 của CSV mốc Evidently khi chấm. ZIP có `evidently.html` để mở trong trình duyệt và `evidently.json` để xử lý bằng máy. Báo cáo lấy tối đa 5.000 dòng theo mẫu cố định trên mỗi tập. [Hướng dẫn báo cáo Evidently](https://docs.evidentlyai.com/quickstart_ml)

ZenML lưu cấu hình, lịch sử pipeline và artifact mặc định trong `ZENML_CONFIG_PATH`. Xem `uv run --locked zenml pipeline runs list` với cùng giá trị biến. Một triển khai ZenML Server riêng có thể cung cấp Dashboard qua endpoint nội bộ và stack Local Orchestrator với artifact store bền vững. [ZenML Local Orchestrator](https://docs.zenml.io/stacks/stack-components/orchestrators/local) · [Xem lịch sử chạy ZenML](https://docs.zenml.io/user-guides/tutorial/fetching-pipelines)

## Rollback và kiểm thử

Rollback nhận phiên bản đích và phiên bản kỳ vọng đang giữ alias. Ví dụ sau chuyển từ bản `2` về `1`. Xác nhận bằng `status`, rồi gửi một kỳ mới và đối chiếu `model_version` trong ZIP.

```powershell
uv run --locked python -m mlops_registry rollback 1 --expect 2
uv run --locked python -m mlops_registry status
```

Việc phát hành model mới đi qua khóa cập nhật alias. Dùng lệnh Registry trên cùng `TELCO_ROOT` với worker để rollback và giữ lịch sử đổi model trong `model_transitions`. Nhãn gửi lại được lưu theo nội dung. Snapshot huấn luyện ưu tiên độ phủ cao hơn. Hai bản khác nhau có cùng độ phủ được xử lý như bản hiệu chỉnh theo thứ tự đến. Khi nhãn một kỳ cũ về muộn, worker tính lại các kỳ đủ điều kiện và dùng kỳ mới nhất đủ điều kiện của champion làm tập kiểm định.

Các phép thử sau dùng thư mục tạm. Phép thử tích hợp dùng nhãn giả lập để kiểm tra các ca retrain và rollback. `smoke_init_train.py` kiểm tra khởi tạo từ thư mục trống ở cả local và VPS.

```powershell
uv run --locked python -X utf8 tests\smoke_api.py
uv run --locked python -X utf8 tests\smoke_mlops.py
uv run --locked python -X utf8 tests\smoke_init_train.py
```

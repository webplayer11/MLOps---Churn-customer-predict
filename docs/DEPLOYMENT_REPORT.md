# Báo cáo bàn giao Telco Churn MLOps

Ngày kiểm chứng 17/12/2026. Môi trường gồm Windows với Python 3.13.3 và Docker Desktop 29.8.0 chạy Linux amd64 với Python 3.12.14. Pilot dùng MLflow SQLite, ZenML Local Orchestrator và kho artifact local. Lộ trình vận hành trên Ubuntu nằm trong [runbook VPS](RUNBOOK_VPS.md).

## Tệp đã thay đổi

| Thành phần | Tệp |
| --- | --- |
| App Windows | `src/desktop_app.py`, `src/remote_client.py` |
| HTTP và hàng đợi | `src/api.py`, `src/job_store.py`, `src/local_worker.py`, `deploy/requirements-api.txt` |
| Pipeline, Registry và giám sát | `src/mlops_pipelines.py`, `src/mlops_registry.py`, `src/mlops_monitor.py`, `src/model_switch.py` |
| Kho object, DVC và bootstrap | `src/artifact_storage.py`, `src/deployment_seed.py`, `.dvc/config`, `.dvc/.gitignore` |
| Đóng gói và cấu hình | `deploy/Dockerfile`, `.dockerignore`, `deploy/compose.yaml`, `deploy/compose.r2.yaml`, `deploy/compose.tunnel.yaml`, `deploy/nginx.conf`, `deploy/.env.example`, `.gitignore`, `.python-version`, `pyproject.toml`, `uv.lock` |
| CI/CD và smoke test | `Jenkinsfile`, `deploy/jenkins_release.sh`, `tests/ci_fixture.py`, `tests/smoke_api.py`, `tests/smoke_mlops.py`, `tests/smoke_deploy.py`, `tests/smoke_init_train.py` |
| Tài liệu và sơ đồ | `README.md`, `docs/Pipeline_MLOps.md`, `docs/API_LOCAL.md`, `docs/MLOPS_LOCAL.md`, `docs/RUNBOOK_VPS.md`, `docs/kien-truc-mlops-telco-churn-vps.drawio` |

Đã dọn `__pycache__/`, dự án Ames Housing tham khảo, sơ đồ AWS cũ ở dạng Draw.io và PNG, cùng tài liệu phạm vi AWS cũ. Bộ CSV mẫu vẫn dùng được từ ZIP. Thư mục CSV giải nén được bỏ qua khi Git dò tệp mới.

## Các phép kiểm tra đã chạy

| Lệnh hoặc thao tác | Kết quả quan sát |
| --- | --- |
| `uv lock --check --offline`, `git diff --check` và phân tích cú pháp các tệp Python | Lockfile hợp lệ với 162 gói. Các tệp Python đã phân tích được. |
| `docker compose --env-file .env.example config --quiet` và kiểm tra cấu hình với cả `compose.r2.yaml`, `compose.tunnel.yaml` | Cả hai cấu hình hợp lệ. |
| `docker compose build api`, `docker compose exec -T api python -VV`, `docker compose exec -T nginx nginx -t` | Image build thành công. Python 3.12.14 chạy trên Linux amd64. NGINX xác nhận cú pháp hợp lệ. |
| `docker compose run --rm -T bootstrap` và `python -m mlops_registry status` | Bundle Windows `lightgbm16-v1` nạp được trên Linux và được đăng ký thành champion phiên bản `1`. |
| `smoke_api.py` và `smoke_mlops.py`, gồm lượt chạy trong container với fixture từ `ci_fixture.py` | Gửi đồng thời chỉ tạo một job. Hàng đợi phục hồi job `running`. Tám lượt job MLOps ghi run. Snapshot nhãn đủ được bảo toàn, nhãn tới muộn mở lại quyết định huấn luyện, dữ liệu kiểm định tách theo thời gian, rollback và đánh giá lại giữ đúng champion. |
| Gửi mẫu CSV qua NGINX bằng client của `smoke_deploy.py` | Chấm 901 khách, ghép đủ 100% nhãn, giữ champion và tải được ZIP có PSI, Evidently cùng manifest. ID và cờ dự đoán khớp luồng Windows, điểm churn khớp với sai số tuyệt đối tối đa cho phép `1e-12`. |
| Chạy app Tk trên Windows ở chế độ local và VPS qua Compose local | Chế độ local khởi động worker và mở ZIP. Chế độ VPS hiển thị bảng dự đoán, chọn lô đã chấm, đối chiếu nhãn và tải ZIP đánh giá hợp lệ. |
| `docker compose restart`, sao lưu hai volume bằng `tar` và khôi phục vào project Compose riêng | Champion và ZIP kiểm thử vẫn đọc được. SHA-256 của ZIP khớp trước và sau khôi phục. |
| Tạo lại API và worker với hai tag image test theo thứ tự triển khai rồi rollback | `/healthz` khỏe với cả hai tag. Champion và SHA-256 của ZIP giữ đúng bản đã kiểm chứng. |
| `python -m artifact_storage` và kiểm thử boto3 với `Stubber` | Adapter local ghi, đọc và xác minh hash. Nhánh R2 xử lý ghi có điều kiện, nhận 412 khi gửi lại, tải lại và so SHA-256 với phản hồi mô phỏng. |
| DVC 3.67.1, `dvc add`, `dvc push` và `dvc pull` giữa hai repo tạm | Remote filesystem khôi phục tệp đúng từng byte. |
| `python local_worker.py --retry-job`, `bash -n` và `cloudflared tunnel run --help` | CLI retry giữ ID và phiên bản, lưu trạng thái lỗi cũ. Các đoạn shell Jenkins và script deploy hợp lệ. Image cloudflared đã kéo được và hỗ trợ `--token-file`. |

Trên fixture tổng hợp Linux, phiên bản Registry chuyển `1 → 2 → 1`. AP tăng từ 0,3258 lên 0,9997 và Recall từ 0,0000 lên 0,9691 trong ca thăng hạng có nhãn giả lập. Các con số này dùng để xác minh cổng chất lượng và rollback.

Image kiểm chứng cuối có tag `telco-churn:verify-final`. Digest local `sha256:10458b629e494613f5607e01e0283728c1bb14b1b5cec7d389970a28c9a964e1`. SHA-256 ZIP dự đoán quan sát sau restart và restore là `b7a34c20aac7c5b1fcf8e7461049f6973698c454ca4a2d6ffeaaec90956ce103`.

Image thử được build từ workspace hiện tại với Git HEAD làm nhãn tham chiếu. CI dùng SHA của commit đầu vào để đặt tag. Sau khi kiểm thử, các container và volume của hai project tạm đã được dọn. Hai tag image thử còn trên máy local.

## Hạng mục cần tài khoản thật

- **VPS và Jenkins** cần máy Ubuntu, quyền SSH, Jenkins controller và credentials. Jenkinsfile đã được chuẩn bị. Các phép thử mà stage Test sử dụng đã chạy trong Linux image. Deploy qua Jenkins cần kiểm thử ở controller và VPS được cấp.
- **Cloudflare R2** cần bucket và credential giới hạn bucket. Kiểm tra kết nối thật bằng probe ghi/đọc/hash, DVC push/pull và phục hồi artifact MLflow theo runbook.
- **Cloudflare Tunnel và Access** cần domain quản lý trong Cloudflare và token được cấp. Cấu hình image, mạng và tham số đã được xác minh tại local. Kiểm thử hostname, xác thực và tải ZIP cần tài nguyên Cloudflare thật.
- Pilot dùng CSV qua HTTP. Google Drive là tùy chọn để triển khai khi có nhu cầu.

## Cập nhật khởi tạo mô hình gốc ngày 18/12/2026

- `local_worker.py`, `job_store.py`, `api.py`, `mlops_pipelines.py`, `mlops_registry.py` và `deployment_seed.py` bổ sung vòng đời `init_train`, khóa phát hành, báo cáo baseline, khôi phục job và kích hoạt model đầu tiên.
- `desktop_app.py` và `remote_client.py` bổ sung trạng thái chờ CSV lịch sử, nút khởi tạo và tóm tắt Train, Validation, Test. `compose.yaml` và `.env.example` đưa ngưỡng AP và Recall vào worker. README, tài liệu pipeline, API và runbook mô tả luồng vận hành từ volume trống.
- Đã chạy `python smoke_init_train.py --fixture …`, `python smoke_api.py --mlops-root … --batches …` và `python smoke_mlops.py --mlops-root …` trong image Linux/Python 3.12. Kiểm tra đã qua ở worker local và FastAPI với ZenML/MLflow. Các ca gồm chấm khi thiếu model, gửi CSV ba cột, ứng viên dưới ngưỡng, gửi trùng, gián đoạn sau kích hoạt, khởi tạo chồng model và chấm/đối chiếu sau khi sẵn sàng. Fixture tổng hợp chấm 1.200 dòng và ghép 100% nhãn ở cả hai chế độ.
- Đã dùng giao diện Tk trên Windows để khởi tạo từ thư mục trống, đọc ZIP baseline và chấm lô mới. Qua chế độ VPS trên Compose local, app khởi tạo model từ CSV Telco, kích hoạt champion bản `1`, chấm lô mới, đối chiếu nhãn và tải ZIP. AP Test đạt 0,6513 và Recall Test đạt 0,6866. Lô kế tiếp chấm 901 khách và ghép đủ 100% nhãn.
- `docker compose --env-file .env.example config --quiet` và `git diff --check` đã qua. Đã dọn thư mục cache Python sinh tự động gồm 5 tệp `.pyc`.

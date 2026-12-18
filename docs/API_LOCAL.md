# API batch Telco Churn

FastAPI tiếp nhận tệp CSV. Worker LightGBM lấy job từ `demo_jobs` trong `TELCO_ROOT` và lưu kết quả lô vào `runs`. API và worker dùng chung thư mục dữ liệu. Với thư mục trống, gửi `init_train` để tạo mô hình đầu tiên.

## Chạy trên Windows

Chạy lệnh từ thư mục `Demo` với môi trường Python đã dùng cho app Windows.

```powershell
..\Mlops\.venv\Scripts\python.exe -m pip install -r deploy\requirements-api.txt
$env:TELCO_ROOT = (Resolve-Path -LiteralPath '..\Mlops').Path
..\Mlops\.venv\Scripts\python.exe -m uvicorn api:create_app --app-dir src --factory --host 127.0.0.1 --port 8000
```

Mở PowerShell thứ hai tại `Demo` để chạy worker. Với mỗi thư mục dữ liệu chỉ cần một worker. Nếu app Windows đang chạy worker cho chính thư mục đó, tiến trình worker thứ hai sẽ chờ khóa.

```powershell
$env:TELCO_ROOT = (Resolve-Path -LiteralPath '..\Mlops').Path
..\Mlops\.venv\Scripts\python.exe -X utf8 src\local_worker.py
```

Mở `http://127.0.0.1:8000/docs` để thử biểu mẫu. Giới hạn CSV mặc định là 64 MiB, điều chỉnh bằng `TELCO_MAX_UPLOAD_BYTES`. Máy chủ có thể yêu cầu Bearer token cho toàn bộ `/v1` khi đặt `TELCO_API_TOKEN` trong môi trường của API. Khi đó, thêm `Authorization: Bearer <token>` vào yêu cầu. `/healthz` phục vụ kiểm tra sức khỏe mà không cần token. Địa chỉ trên chỉ lắng nghe loopback.

- [FastAPI · Nhận tệp và biểu mẫu multipart](https://fastapi.tiangolo.com/tutorial/request-forms-and-files/)
- [Uvicorn · Tham số khởi chạy](https://uvicorn.dev/settings/)

## Hợp đồng HTTP

| Phương thức và đường dẫn | Hành vi |
| --- | --- |
| `GET /healthz` | Trả `200` khi `ready=true`. Trả `503` với `worker_online=true` và `needs_initial_model=true` khi worker đang chờ CSV khởi tạo. API vẫn tiếp nhận `init_train` ở trạng thái đó. |
| `POST /v1/jobs` | `multipart/form-data` với `file` và `kind` (`init_train`, `score` hoặc `evaluate`). `as_of` theo `YYYY-MM-DD` bắt buộc với `score` và `evaluate`, mặc định ngày UTC hiện tại với `init_train`. Chỉ `evaluate` yêu cầu `score_run_id`. Trả `202` với `job_id`, `state` và `duplicate`. |
| `GET /v1/jobs/{job_id}` | Trả `queued`, `running`, `done` hoặc `error` cùng thông báo và mốc thời gian UTC. Khi xong có `summary`, phiên bản model và `zip_size`. `score` và `evaluate` có `score_run_id`. |
| `GET /v1/jobs/{job_id}/result` | Trả ZIP khi job hoàn tất. Job chưa có kết quả trả `409`. |
| `GET /v1/runs` | Trả `runs` với `score_run_id`, `as_of`, `release` và `model_version` cho từng lô đã chấm. |

Tệp nhãn cần `customerID,as_of,Churn`. Chọn `score_run_id` từ lô gốc rồi dùng chính `as_of` của lô đó. Nếu lô chưa sẵn sàng, API trả `409` với `detail.code=score_run_unavailable`. Giữ CSV nhãn ở nguồn để gửi lại khi lô xuất hiện trong `GET /v1/runs`.

## Khởi tạo mô hình gốc

CSV lịch sử cần đủ các cột dưới đây. Giữ `Churn` là `Yes` hoặc `No`. Worker lọc `DSL` và `Fiber optic`, yêu cầu ít nhất 200 khách Internet với tối thiểu 20 dòng mỗi lớp.

```csv
customerID,gender,SeniorCitizen,Partner,Dependents,tenure,InternetService,OnlineSecurity,OnlineBackup,DeviceProtection,TechSupport,StreamingTV,StreamingMovies,Contract,PaperlessBilling,MonthlyCharges,TotalCharges,Churn
```

Trên Windows, gửi CSV vào API local đang chạy rồi dùng `job_id` trả về để theo dõi.

```powershell
curl.exe -fsS -F 'kind=init_train' -F 'file=@C:\Data\telco-history.csv' http://127.0.0.1:8000/v1/jobs
```

Worker trả `error` có hướng dẫn khi nhận CSV đối chiếu ba cột, thiếu dữ liệu để chia tập hoặc chất lượng Test thấp. Khi worker báo đang chờ model đầu tiên, API trả `409` với mã `initial_model_required` cho lần gửi `score`. Có thể gửi lại cùng CSV chấm sau khi `/healthz` báo sẵn sàng. Job chấm đã xếp khi worker offline sẽ tiếp tục sau khi có model. Job `init_train` cùng nội dung trả cùng `job_id` dù đổi `as_of`. Nếu đã có model local hoặc alias `champion`, worker từ chối lần khởi tạo khác và giữ model đang phục vụ.

ZIP của `init_train` gồm `report.md`, `baseline.csv` và `manifest.json`. Trường `summary` ghi baseline của cả ba tập, ngưỡng dự đoán và phiên bản model. `/healthz` chuyển sang `ready=true` khi worker nạp được bản đã phát hành.

Gửi lại cùng loại job, ngày chốt, SHA-256 và lô gốc sẽ trả cùng `job_id`, kể cả khi gửi đồng thời hoặc khi job đã hoàn tất. Với hai CSV khác nội dung trong cùng kỳ và cùng phiên bản model, lần chấm thành công đầu tiên giữ lô gốc. Worker trả `error` cho lần chấm bằng tệp khác. Job đối chiếu giữ riêng từng bản CSV nhãn đã gửi. Giới hạn dung lượng trả `413`, còn lỗi kiểm tra biểu mẫu trả `422`.

API ghi `input.csv` và `request.json` trong thư mục tạm trên cùng volume rồi đổi tên thành thư mục job. Worker kiểm tra lại số byte và SHA-256 trước khi đọc CSV. Các job `queued` và `running` được tiếp tục sau khi worker khởi động lại. Lô đã chấm và kết quả có sẵn vẫn đọc được sau khi API khởi động lại. Khi sao lưu, giữ `demo_jobs`, `runs`, `models` và các snapshot đầu vào huấn luyện trong cùng cây dữ liệu.

Sau khi xử lý nguyên nhân của một job `error`, dừng worker, chạy `python src\local_worker.py --retry-job <JOB_ID>` với cùng `TELCO_ROOT`, rồi khởi động worker lại. Job giữ ID, CSV đầu vào và phiên bản đã ghim, còn trạng thái trước đó được lưu trong thư mục `attempts/` của job.

ZIP chấm giữ `predictions.csv`, `alerts.csv`, `drift.csv`, các tệp kịch bản và `report.md`. ZIP đối chiếu có thêm `metrics.json`, `segments.csv` và `decision.json`. `manifest.json` ghi `job_id`, `score_run_id`, `kind`, `as_of`, `model_version` và đường dẫn tương đối, SHA-256, kích thước của CSV. Một bản manifest cũng nằm trong thư mục job.

## Kiểm thử HTTP

Lệnh sau tự chạy Uvicorn và worker trên loopback với token tạm, một bản sao gói model và mẫu từ `samples/app_test_batches.zip`. Các tiến trình và dữ liệu kiểm thử được dọn khi kết thúc. Chạy từ `Demo`.

```powershell
..\Mlops\.venv\Scripts\python.exe -m pip install -r deploy\requirements-api.txt httpx==0.29.0
..\Mlops\.venv\Scripts\python.exe -X utf8 tests\smoke_api.py
```

Kiểm thử bao gồm gửi lặp đồng thời, nạp lại hàng đợi sau khi khởi động lại, đối chiếu đúng lô, xác minh ZIP và SHA-256, so CSV dự đoán với luồng local, cùng nhánh giữ model. Dùng `--mlops-root` hoặc `--batches` nếu dữ liệu nằm ở đường dẫn khác.

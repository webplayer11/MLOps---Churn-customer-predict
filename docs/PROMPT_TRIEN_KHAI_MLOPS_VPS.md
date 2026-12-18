# Prompt triển khai Telco Churn MLOps trên VPS

Sao chép nội dung từ mục **Yêu cầu cho Codex** vào một phiên Codex đang mở workspace Telco Churn. Có thể điền các biến triển khai bên dưới nếu đã biết. Điền giá trị bí mật trực tiếp trong trình quản lý bí mật hoặc cấu hình máy chủ.

## Yêu cầu cho Codex

Bạn đang làm việc trên dự án **Telco Churn**. Hãy triển khai kiến trúc MLOps batch trên VPS Ubuntu theo sơ đồ `Demo/kien-truc-mlops-telco-churn-vps.drawio`. Hãy trực tiếp chỉnh mã, cấu hình và kiểm thử các phần có thể xác minh trong workspace. Với những bước cần tài khoản, domain, VPS hoặc quyền bên ngoài, hãy bàn giao cấu hình mẫu và runbook đủ để người vận hành tự thực hiện và kiểm tra được kết quả.

### 1. Đọc repo trước khi chỉnh

- Đọc `Demo/desktop_app.py`, `Demo/local_worker.py`, `Demo/Mo_Demo.cmd`, `Demo/README.md`, `Demo/Pipeline_MLOps.md`, `Mlops/requirements.txt` và sơ đồ VPS. Đọc quy ước repo nếu có. Workspace gốc có nhiều thư mục. Repo app nằm trong `Demo/`.
- Kiểm tra thay đổi hiện có và giữ phần việc người dùng đang làm. Dùng các entry point bình thường để kiểm thử. Xác định đoạn nào đã chạy local, đoạn nào mới có trên sơ đồ, và thư viện nào tương thích với Python 3.12 trên Linux.
- Xem `Demo/eda-to-mlops-pipeline-main/` như tài liệu tham khảo nếu cần. Dùng dữ liệu, schema, LightGBM và nghiệp vụ của Telco Churn làm chuẩn.

### 2. Luồng đích và vai trò công nghệ

```text
App Windows → Cloudflare Tunnel / Access → NGINX → FastAPI + Uvicorn
    → hàng đợi trên VPS → worker Python / ZenML
    → chấm lô LightGBM → lưu dự đoán, đặc trưng và phiên bản model trên R2
    → nhãn thực tế đến sau → đối chiếu đúng lô đã chấm
    → đủ điều kiện → retrain → kiểm định theo thời gian
    → ứng viên đạt → đổi alias champion trong MLflow → lô kế tiếp dùng model mới

API trả job_id, trạng thái, bản xem nhanh và ZIP về App Windows.
Jenkins chạy kiểm thử, build image và triển khai Docker Compose trên VPS Ubuntu.
```

- **App Windows** giữ luồng chọn hoặc kéo thả CSV, chọn ngày chốt, chọn lô đã chấm khi tải nhãn, xem bảng tóm tắt và tải ZIP. Giữ chế độ local hiện tại. Thêm chế độ kết nối VPS bằng cấu hình URL và xác thực. Google Drive là kênh nhập tùy chọn. Nếu làm adapter Drive, dùng cùng hợp đồng job và đặt sau luồng API chính.
- **FastAPI + Uvicorn** tiếp nhận và trả kết quả. **Worker** xử lý nền. API và worker dùng volume bền vững để trao đổi job. Khởi đầu với một worker trên một VPS. Mô tả cách lưu job và phục hồi khi worker khởi động lại.
- **ZenML** chạy các pipeline chấm lô, đối chiếu nhãn, huấn luyện và phát hành bằng các hàm Python tái sử dụng từ dự án. Dùng local orchestrator cho bản Compose một VPS. Lưu lịch sử chạy và artifact bền vững, và làm rõ cách mở ZenML Dashboard nếu triển khai dashboard riêng.
- **Python 3.12 + uv** là mục tiêu cho image Linux. Khóa dependency và phiên bản tool trong tệp dự án. Kiểm tra nạp và chấm model đã lưu. Nếu model cũ cần tái tạo, cung cấp lệnh tạo bản phát hành mới và đối chiếu kết quả trước khi đổi phiên bản đang dùng.
- **DVC + Git** truy vết các snapshot huấn luyện được quản lý. **Cloudflare R2** lưu tệp theo prefix riêng cho dữ liệu nguồn, dự đoán, nhãn và artifact. Dùng khóa đối tượng bất biến hoặc manifest có hash cho từng lần chạy. DVC dùng endpoint tương thích S3 của R2. Nếu cấu hình ZenML Artifact Store trên R2, kiểm chứng chức năng của stack với endpoint tùy chỉnh. Volume local bền vững là phương án cho artifact ZenML nếu driver cần API S3 mà R2 thiếu.
- **MLflow Tracking** lưu metric, tham số, ngưỡng, Git revision và manifest đầu vào. **MLflow Model Registry** quản lý phiên bản và alias `champion`. Chế độ VPS lấy bản đang phục vụ từ Registry. Mỗi lần chấm ghi lại số phiên bản cụ thể. Dùng backend database phù hợp với bản MLflow đã chọn. SQLite đặt trên volume có thể dùng cho pilot đơn máy. Nếu triển khai ZenML Server riêng, dùng backend mà bản ZenML đó hỗ trợ.
- **Evidently AI** tạo báo cáo chất lượng dữ liệu và drift đặc trưng/điểm dự đoán. Duy trì khả năng đối chiếu PSI hiện có trong giai đoạn chuyển đổi. Dùng nhãn đã ghép để đánh giá AP, Recall và quyết định retrain. Kiểm thử tạo báo cáo thực tế với phiên bản thư viện đã khóa.
- **NGINX + Cloudflare Tunnel** đưa lưu lượng HTTPS từ app tới API. **Cloudflare Access** kiểm soát truy cập nếu mở API hoặc dashboard ra ngoài. Giới hạn API quản trị, MLflow và ZenML Dashboard ở mạng nội bộ hoặc qua Access cấu hình riêng. **Jenkins** phụ trách CI/CD ứng dụng, còn ZenML chạy các bước ML khi có job.
- Dùng nguồn CSV khách hàng và CSV nhãn làm giao diện dữ liệu. SQL Server, ASP.NET Core, Ollama, Colab và AWS ECS nằm ngoài phạm vi cấu hình này.

### 3. Hợp đồng nhận job và trả kết quả

Thiết kế hoặc điều chỉnh đường dẫn để nhất quán với mã hiện có. Nếu dùng tên dưới đây, ghi chúng vào tài liệu API và smoke test:

| Endpoint | Dữ liệu và hành vi |
| --- | --- |
| `POST /v1/jobs` | Multipart gồm `file`, `kind=score\|evaluate`, `as_of`, và `score_run_id` khi đối chiếu nhãn. Có thể ánh xạ tương thích từ cặp `as_of` và `release` hiện tại nếu xác định được duy nhất lô gốc. Trả `202` và `job_id` sau khi tệp được ghi hoàn chỉnh. |
| `GET /v1/jobs/{job_id}` | Trả `queued`, `running`, `done` hoặc `error`, thời gian, thông báo và phần tóm tắt phù hợp với app. Với nguồn có thể gửi nhãn trước dự đoán, xử lý trạng thái chờ lô gốc rõ ràng. |
| `GET /v1/jobs/{job_id}/result` | Trả ZIP khi kết quả sẵn sàng. Giữ các tệp và nội dung app đang cần. |
| `GET /v1/runs` | Liệt kê lô đã chấm để người dùng chọn lô đối chiếu, gồm `score_run_id`, `as_of` và phiên bản model. |
| `GET /healthz` | Trạng thái sẵn sàng ở mức đủ để kiểm tra triển khai, với phản hồi phù hợp cho hạ tầng gọi tự động. |

- CSV nhãn cần `customerID,as_of,Churn`. `as_of` là ngày chốt của **lô dự đoán**, không đổi theo ngày nhãn được gửi. Tính và xác minh kích thước, SHA-256 trên máy chủ. Ghi tệp và metadata hoàn chỉnh trước khi worker nhận.
- Giữ cách đọc và kiểm tra dữ liệu, PSI, kịch bản S0–S5 và báo cáo của worker nơi còn phù hợp. App giữ khả năng hiển thị tóm tắt và tải toàn bộ kết quả qua ZIP. Viết manifest có `job_id`, `score_run_id`, loại tác vụ, `as_of`, đường dẫn và hash đầu vào, phiên bản model, cùng mã chạy ZenML/MLflow khi có.
- Khử trùng theo loại tác vụ, kỳ, nội dung tệp và lô dự đoán liên quan. Xác định hành vi khi nhận tệp khác nội dung cho cùng kỳ. Giữ các bản dữ liệu cần truy vết để một yêu cầu hợp lệ có thể chạy lại khi cần.

### 4. Vòng phản hồi và kiểm tra hồi quy

- Giữ các ngưỡng cấu hình hiện tại nếu repo chưa thay đổi chúng. Mặc định worker đang dùng độ phủ nhãn 100%, đủ hai lớp, ít nhất 50 ca churn, AP hoặc Recall giảm hơn 0,05 so với baseline và ít nhất hai kỳ đạt điều kiện. Chỉ để lô của phiên bản đang phục vụ kích hoạt retrain. Dùng kỳ trước để học và kỳ kiểm định riêng để so sánh. Chỉ thăng hạng nếu AP và Recall đều ít nhất bằng model hiện tại và một trong hai tăng.
- Kiểm tra ba ca đã từng tái hiện và sửa nếu còn tồn tại. **Nhãn thiếu đến sau nhãn đủ**, **nhãn kỳ cũ tới muộn sau khi kỳ mới đã lưu quyết định chưa đủ kỳ**, và **chạy lại đánh giá cũ sau rollback**. Tách kết quả đánh giá tái sử dụng được khỏi thao tác phát hành. Tính quyết định dựa trên các phiên bản snapshot liên quan và trạng thái model hiện tại. Giữ tác vụ đổi model đúng một lần và kiểm tra trạng thái phiên bản trước khi đổi.
- Với ZenML, kiểm soát cache cho bước đọc nguồn có thể thay đổi và bước có tác dụng phụ như ghi trạng thái, xuất báo cáo hoặc cập nhật Registry. Tắt cache ZenML ở những bước cần chạy lại. Giải quyết idempotency và tính nhất quán của trạng thái ở tầng nghiệp vụ.
- Chạy ít nhất một cặp CSV mẫu từ đường đi bình thường của app hoặc API, kiểm tra ZIP, ghép đúng lô, kiểm tra gửi lặp và xác nhận một trường hợp giữ model. Kiểm tra nhánh phát hành và rollback bằng dữ liệu kiểm thử riêng. So kết quả chấm với bản local trước khi gọi đó là tương đương. Dùng fixture gọn trong CI.

### 5. Hồ sơ phải bàn giao

1. Mã nguồn và cấu hình cho API, worker, ZenML, MLflow và giám sát. Cấu hình app có chế độ local và chế độ VPS. Kho lưu trữ có adapter local để chạy smoke test khi R2 chưa sẵn sàng.
2. Dockerfile, Compose, mẫu NGINX, cấu hình tham chiếu Cloudflare Tunnel, `.env.example` và Jenkinsfile phù hợp với cách repo đang bố trí. Giữ dữ liệu bền vững qua restart. Dùng placeholder tên host, bucket, endpoint và secret reference. Có lệnh kiểm tra `docker compose config`, build, chạy test và rollback phiên bản ứng dụng. Rollback model đi qua Registry và có cách độc lập để xác nhận phiên bản đang phục vụ.
3. **Runbook VPS bằng tiếng Việt** với các bước bên dưới. Với mỗi bước có thao tác trên dashboard hoặc câu lệnh, giá trị cần điền, cách xác minh và lỗi thường gặp. Dẫn liên kết tài liệu chính thức. Kiểm tra phiên bản lệnh và tham số theo tài liệu hiện hành trước khi chốt.
4. Báo cáo cuối nêu file đã thêm/sửa, lệnh thực sự đã chạy và kết quả quan sát được. Ghi rõ môi trường đã kiểm chứng và bước còn phụ thuộc tài khoản bên ngoài. Nếu bị chặn, vẫn hoàn thiện phần local, cấu hình mẫu và runbook có điểm tiếp tục rõ ràng. Bàn giao bản cập nhật sơ đồ `.drawio` nếu luồng triển khai được thay đổi đáng kể.

### 6. Các bước cần có trong runbook

| Hạng mục | Hướng dẫn và phép kiểm tra bắt buộc |
| --- | --- |
| **VPS Ubuntu** | Chuẩn bị user SSH và thư mục triển khai, cài Docker Engine cùng Compose plugin, kiểm tra `docker version` và `docker compose version`. Hướng dẫn đặt cấu hình và volume bền vững, cách xem log, backup và khôi phục phần trạng thái cần giữ. Kiểm chứng API qua mạng nội bộ trước khi mở hostname. |
| **Cloudflare R2 + DVC** | Tạo bucket riêng tư, cấp R2 S3 credentials giới hạn theo bucket, lấy Account ID và endpoint `https://<ACCOUNT_ID>.r2.cloudflarestorage.com`. Điền tên bucket, endpoint và thông tin xác thực ở nơi quản lý secret. Cấu hình DVC remote dùng cùng endpoint. Thử ghi, đọc và xác minh hash một object thử trước khi bật job hoặc chuyển dữ liệu thật. Kiểm tra riêng `dvc push/pull`, artifact MLflow và đường lưu kết quả của worker. |
| **Domain, Cloudflare Tunnel và Access** | Chuẩn bị domain do tài khoản Cloudflare quản lý, tạo tunnel, chạy `cloudflared` trên VPS, cấu hình hostname trỏ vào NGINX và quyền truy cập nếu cần. Giải thích origin URL khi connector nằm cùng mạng Compose. Kiểm tra `/healthz`, gửi một CSV thử qua hostname, rồi kiểm tra tra trạng thái và tải ZIP qua Access. Ghi rõ phương án xác thực app Windows mà triển khai chọn. |
| **ZenML, MLflow và model ban đầu** | Khởi động dịch vụ cần thiết, tạo stack, kết nối tracker, chạy chấm thử và mở lịch sử ZenML. Đăng ký model ban đầu, gán alias `champion`, kiểm tra lô ghi lại đúng phiên bản. Hướng dẫn xem phiên bản và rollback khi cần. |
| **Jenkins** | Chỉ rõ Jenkins controller/agent ở đâu, kết nối repo, cấu hình credentials và cách đưa image tới VPS theo phương án đã chọn. Tách các stage test, build, deploy và smoke test. Hướng dẫn xác nhận bản đang chạy và dùng image tag hoặc digest đã biết khi rollback ứng dụng. |
| **Google Drive nếu được chọn** | Tạo hai thư mục cho dự đoán và nhãn, cấp quyền đọc cho định danh của import worker, cấu hình folder ID, chạy kiểm thử tải một tệp và gửi lại cùng tệp để xác nhận dedup. Tầng Drive phải đẩy job vào cùng luồng xử lý với API. |

Biến điền khi triển khai. Giá trị bí mật được nhập qua nơi lưu secret phù hợp, không đưa vào lệnh được ghi log hoặc nội dung chat.

```text
VPS_HOST=<IP-hoặc-hostname>
DEPLOY_USER=<user-ssh>
API_HOSTNAME=<mlops.example.com>
R2_ACCOUNT_ID=<account-id>
R2_BUCKET=<bucket-riêng-tư>
R2_PREFIX=<prefix-dự-án>
R2_ENDPOINT=https://<ACCOUNT_ID>.r2.cloudflarestorage.com
MLFLOW_TRACKING_URI=<URL-nội-bộ>
ZENML_SERVER_URL=<URL-nội-bộ-nếu-dùng-server>
JENKINS_URL=<URL-nếu-có>
DRIVE_PREDICT_FOLDER_ID=<tùy-chọn>
DRIVE_LABELS_FOLDER_ID=<tùy-chọn>
```

Làm theo thứ tự **kiểm tra bản hiện tại → chạy API và vòng job local → tích hợp ZenML/MLflow/Evidently → kiểm tra Compose → cấu hình R2 và VPS → bật hostname Cloudflare → CI/CD**. Các thao tác tạo hoặc thay đổi tài nguyên thật, gửi dữ liệu thật và triển khai lên VPS thực hiện khi đã có quyền cho đúng tài khoản/máy chủ. Nếu chưa có quyền, bàn giao lệnh và bước xác minh tương ứng.

### Tài liệu tham chiếu cho triển khai

- [Cài Docker Engine trên Ubuntu](https://docs.docker.com/engine/install/ubuntu/) · [Dùng Compose trên một máy chủ](https://docs.docker.com/compose/how-tos/production/)
- [Tạo thông tin xác thực R2](https://developers.cloudflare.com/r2/api/tokens/) · [Endpoint S3 của R2](https://developers.cloudflare.com/r2/get-started/s3/) · [Tương thích API](https://developers.cloudflare.com/r2/api/s3/api/)
- [Cấu hình DVC cho S3-compatible storage](https://doc.dvc.org/user-guide/data-management/remote-storage/amazon-s3)
- [Thiết lập Cloudflare Tunnel](https://developers.cloudflare.com/tunnel/get-started/) · [Cloudflare Access service tokens](https://developers.cloudflare.com/cloudflare-one/access-controls/service-credentials/service-tokens/)
- [ZenML Local Orchestrator](https://docs.zenml.io/stacks/stack-components/orchestrators/local) · [ZenML S3 Artifact Store](https://docs.zenml.io/stacks/stack-components/artifact-stores/s3) · [Tích hợp MLflow](https://docs.zenml.io/stacks/stack-components/experiment-trackers/mlflow)
- [Kho artifact của MLflow](https://mlflow.org/docs/latest/ml/tracking/artifact-stores/) · [MLflow Model Registry](https://mlflow.org/docs/latest/ml/model-registry/)
- [Evidently cho dữ liệu và mô hình ML](https://docs.evidentlyai.com/quickstart_ml) · [Jenkinsfile](https://www.jenkins.io/doc/book/pipeline/jenkinsfile/)

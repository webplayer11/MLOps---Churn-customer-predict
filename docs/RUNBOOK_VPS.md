# Runbook triển khai Telco Churn trên VPS Ubuntu

Kiến trúc dùng một VPS và một worker. NGINX nhận lưu lượng ở loopback và trên mạng Compose. API và worker dùng chung volume trạng thái. MLflow Tracking dùng SQLite riêng. ZenML Local Orchestrator chạy trong worker và lưu lịch sử trên volume. Cloudflare Tunnel và R2 được bật bằng các tệp Compose bổ sung.

## 1. Chuẩn bị VPS và cài Docker

Dùng Ubuntu 24.04 LTS hoặc bản Ubuntu còn được Docker hỗ trợ. Tạo tài khoản triển khai, cấu hình khóa SSH và kiểm tra đăng nhập bằng khóa trước khi chạy các lệnh tiếp theo. Nhóm `docker` có quyền tương đương root đối với máy chủ, nên dùng tài khoản VPS dành cho hệ thống này. [Docker Engine trên Ubuntu](https://docs.docker.com/engine/install/ubuntu/) · [Quyền của nhóm Docker](https://docs.docker.com/engine/install/linux-postinstall/)

```bash
sudo adduser deploy
sudo install -d -o deploy -g deploy -m 0750 /opt/telco-churn
sudo apt update
sudo apt install -y ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
. /etc/os-release
sudo tee /etc/apt/sources.list.d/docker.sources >/dev/null <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: ${UBUNTU_CODENAME:-$VERSION_CODENAME}
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF
sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo usermod -aG docker deploy
```

Sau khi đăng nhập lại bằng user triển khai, chạy `docker version`, `docker compose version`, `docker info --format '{{.OSType}} {{.Architecture}}'`. Nếu không kết nối được daemon, xem `sudo systemctl status docker`. Nếu lỗi quyền trên socket, kiểm tra `id` và đăng nhập lại.

## 2. Chạy thử bằng storage local

Đưa repo lên VPS. Trong `.env`, đặt cổng NGINX và tên image. Nạp `TELCO_API_TOKEN` qua môi trường hoặc tệp được quản lý quyền. Với volume trống, gửi CSV lịch sử có đủ đặc trưng và nhãn `Churn` bằng job `init_train` để tạo model đầu tiên. [Compose trên một máy chủ](https://docs.docker.com/compose/how-tos/production/) · [uv trong Docker](https://docs.astral.sh/uv/guides/integration/docker/)

```bash
cd /opt/telco-churn
umask 077
cp -n deploy/.env.example .env
chmod 600 .env
export TELCO_GIT_REVISION=$(git rev-parse HEAD)
docker compose --env-file .env -f deploy/compose.yaml config --quiet
docker compose --env-file .env -f deploy/compose.yaml build api
docker compose --env-file .env -f deploy/compose.yaml up -d --no-build
docker compose -f deploy/compose.yaml exec -T api python -VV
docker compose -f deploy/compose.yaml exec -T nginx nginx -t
```

Trên VPS, chạy lệnh dưới đây bằng biến `TELCO_API_TOKEN` đã nạp vào phiên shell nếu máy chủ dùng Bearer token. Có thể gửi cùng CSV bằng nút **Khởi tạo mô hình gốc** trên app qua Tunnel đã cấu hình.

```bash
curl -fsS -H "Authorization: Bearer $TELCO_API_TOKEN" -F 'kind=init_train' \
  -F 'file=@/path/telco-history.csv' http://127.0.0.1:8080/v1/jobs
```

Dùng `job_id` trả về để xem trạng thái và tải ZIP. Khi job `done`, kiểm tra champion và `/healthz`.

```bash
docker compose -f deploy/compose.yaml exec -T worker python -m mlops_registry status
curl -fsS http://127.0.0.1:8080/healthz
```

`/healthz` trả `503` với `needs_initial_model=true` khi worker đang chờ dữ liệu. Nếu job báo lỗi, xem `docker compose logs --tail 100 mlflow worker api nginx` và kiểm tra schema, số dòng mỗi lớp, AP và Recall trong thông báo job.

Để triển khai bằng bundle tin cậy có sẵn, đặt release trong `bootstrap/models/lightgbm16-v1/` và CSV huấn luyện trong `bootstrap/input/WA_Fn-UseC_-Telco-Customer-Churn.csv`. Đặt `TELCO_BOOTSTRAP_DIR` nếu dùng thư mục khác có cấu trúc tương đương. Cấp quyền đọc cho UID 10001 và chạy `docker compose run --rm -T bootstrap`. Sau đó kiểm tra `/healthz` và phiên bản champion.

Dùng [smoke_deploy.py](../tests/smoke_deploy.py) để gửi một cặp CSV đúng kỳ, đợi ZIP, kiểm tra gửi lặp, ghép nhãn và phiên bản. Script dùng Python chuẩn và nhận các biến xác thực của app Windows. Chọn cặp kiểm thử riêng cho máy chủ. Ví dụ cặp mẫu mang kỳ 2026-12-10 dùng ngày chốt 2026-12-10.

```bash
export TELCO_API_URL=http://127.0.0.1:8080
python3 tests/smoke_deploy.py --score /path/predict.csv --labels /path/labels.csv --as-of 2026-12-10 --model-version 1 --expect-keep
docker compose -f deploy/compose.yaml restart api worker mlflow nginx
curl -fsS http://127.0.0.1:8080/healthz
python3 tests/smoke_deploy.py --verify-job <SCORE_JOB_ID>
```

So `zip_sha256` sau restart với `score_zip_sha256` của lần đầu. Khi worker dừng giữa job, nó nhận lại job còn ở trạng thái `running` và giữ phiên bản chấm đã ghi. NGINX hỗ trợ lượt gửi tới 65 MiB cả phần multipart. API mặc định giới hạn phần CSV ở 64 MiB.

Sau khi xử lý nguyên nhân của job `error`, có thể xếp lại cùng yêu cầu. Dùng `docker compose stop worker`, tiếp theo `docker compose run --rm -T --no-deps worker python local_worker.py --retry-job <JOB_ID>` rồi `docker compose up -d --no-build worker`. Kiểm tra `GET /v1/jobs/{job_id}` và thư mục `attempts/` của job. Dùng cùng các tệp Compose của môi trường cho cả ba lệnh.

## 3. R2 và DVC

Trong Cloudflare Dashboard, mở **R2 Object Storage**, tạo bucket riêng tư và cấp API token S3 giới hạn bucket với quyền đọc/ghi object. Lấy Account ID và endpoint `https://<ACCOUNT_ID>.r2.cloudflarestorage.com`. Điền `R2_BUCKET`, `R2_ENDPOINT`, `R2_PREFIX` trong `.env`. Tạo tệp credentials ở `R2_CREDENTIALS_FILE`, nhập riêng trong nơi quản lý bí mật với profile bên dưới. Cấp quyền đọc tệp cho UID 10001 của worker và MLflow. [Tạo token R2](https://developers.cloudflare.com/r2/api/tokens/) · [Tương thích S3 của R2](https://developers.cloudflare.com/r2/api/s3/api/)

```ini
[default]
aws_access_key_id = <R2_ACCESS_KEY_ID>
aws_secret_access_key = <R2_SECRET_ACCESS_KEY>
```

Trên VPS, thư mục `.secrets` có mode 0700. Dùng `sudo chown 10001:10001 .secrets/r2-credentials` và `sudo chmod 0400 .secrets/r2-credentials` cho đường dẫn mặc định. Lệnh tạo tệp nên dùng trình quản lý secret hoặc trình soạn thảo trên máy chủ. Khởi tạo môi trường R2 trước khi seed model. Khi chuyển từ kho MLflow local đã có lịch sử, cần sao chép đầy đủ artifact cũ tới đích tương ứng và kiểm chứng tải lại trước lúc chuyển đường dẫn. SQLite và ZenML mặc định vẫn lưu trên volume.

```bash
docker compose -f deploy/compose.yaml -f deploy/compose.r2.yaml config --quiet
docker compose -f deploy/compose.yaml -f deploy/compose.r2.yaml up -d --no-build
docker compose -f deploy/compose.yaml -f deploy/compose.r2.yaml exec -T worker python -m artifact_storage
```

Probe ghi tệp tổng hợp hai lần, tải lại và kiểm tra SHA-256. Sau khi probe thành công, gửi `init_train` hoặc chạy `bootstrap` nếu dùng bundle có sẵn. Chạy smoke HTTP và kiểm tra `manifest.json` có `s3://` cho các object nguồn, nhãn, dự đoán, đặc trưng và báo cáo. Worker tách các prefix `source`, `predictions`, `labels`, `artifacts`. MLflow dùng `mlflow` và DVC dùng `dvc`. MLflow proxy truy cập artifact nên app Windows chỉ cần xác thực API. Lỗi 403 thường liên quan token, quyền bucket hoặc Account ID. Kiểm tra UID đọc tệp secret nếu boto3 báo thiếu thông tin xác thực.

Dùng DVC cho snapshot huấn luyện được quản lý cùng Git. Chạy từ bản checkout có `.dvc/config`. Đặt các biến `R2_BUCKET`, `R2_PREFIX`, `R2_ENDPOINT` từ cấu hình đã xác minh và nạp credential của DVC qua `AWS_SHARED_CREDENTIALS_FILE` hoặc profile AWS. File credential phải đọc được bởi user chạy DVC. Dùng fixture nhỏ để xác minh remote trước khi chuyển dữ liệu chính thức. [DVC remote tương thích S3](https://doc.dvc.org/user-guide/data-management/remote-storage/amazon-s3)

```bash
dvc() { uv tool run --from 'dvc[s3]==3.67.1' dvc "$@"; }
dvc version
dvc remote add --local --force --default r2 "s3://$R2_BUCKET/$R2_PREFIX/dvc"
dvc remote modify --local r2 endpointurl "$R2_ENDPOINT"
dvc remote modify --local r2 region auto
mkdir -p snapshots
printf 'telco-dvc-probe\n' > snapshots/probe.txt
dvc add snapshots/probe.txt
dvc push -r r2 snapshots/probe.txt.dvc
sha256sum snapshots/probe.txt
```

Chép `snapshots/probe.txt.dvc` sang một checkout thử chưa có cache, cấu hình cùng remote, chạy `dvc pull -r r2 snapshots/probe.txt.dvc` và so SHA-256. Với bộ huấn luyện chính thức, dùng đường dẫn snapshot riêng theo phiên bản, lưu tệp `.dvc` và thay đổi `.gitignore` vào Git. Dùng hash của snapshot đã pull để xác nhận CSV đưa vào thư mục bootstrap.

## 4. Cloudflare Tunnel và app Windows

Trong Cloudflare One, tạo một tunnel được quản lý từ xa. Tạo ứng dụng Access tự quản lý cho hostname API và tạo service token dành cho app. Thêm policy **Service Auth** cho token đó. Sau khi policy sẵn sàng, thêm public hostname `mlops.example.com` trong tunnel, chọn loại **HTTP** với origin `nginx:8080`. `localhost` của container connector là chính nó. [Thiết lập Tunnel](https://developers.cloudflare.com/tunnel/setup/) · [Access service token](https://developers.cloudflare.com/cloudflare-one/access-controls/service-credentials/service-tokens/)

Lưu nội dung token tunnel trong tệp `CLOUDFLARE_TUNNEL_TOKEN_FILE`. Dùng `docker image inspect cloudflare/cloudflared:2026.12.1 --format '{{.Config.User}}'` để xác nhận UID của image sau khi pull và cấp quyền đọc tệp cho UID đó. Dùng lệnh bên dưới cho cấu hình R2 + Tunnel. Có thể bỏ tệp `compose.r2.yaml` khi pilot dùng storage local.

```bash
docker compose -f deploy/compose.yaml -f deploy/compose.r2.yaml -f deploy/compose.tunnel.yaml config --quiet
docker compose -f deploy/compose.yaml -f deploy/compose.r2.yaml -f deploy/compose.tunnel.yaml up -d --no-build
docker compose -f deploy/compose.yaml -f deploy/compose.r2.yaml -f deploy/compose.tunnel.yaml logs --tail 50 cloudflared
```

Xem connector ở trạng thái **Healthy** và kiểm tra DNS trỏ vào tunnel. Nếu thấy 502, kiểm tra container connector và NGINX có chung mạng edge, dùng origin `nginx:8080`. Lỗi 401/403 cần kiểm tra policy Service Auth, hạn token, header Access và Bearer token của API nếu bật. NGINX chỉ phục vụ `/healthz` và `/v1/`. Dashboard ZenML và MLflow chỉ dùng trong mạng vận hành.

Trên Windows, cấu hình biến môi trường cho phiên chạy app bằng nguồn secret của tổ chức. Khi đặt `TELCO_API_URL`, app dùng VPS để gửi CSV, chọn lô đã chấm, theo dõi job và tải ZIP. Khi bỏ biến đó, app dùng luồng thường trên máy.

| Biến Windows | Giá trị |
| --- | --- |
| `TELCO_API_URL` | `https://mlops.example.com` |
| `CF_ACCESS_CLIENT_ID` | Client ID của Access service token |
| `CF_ACCESS_CLIENT_SECRET` | Client Secret của cùng token |
| `TELCO_API_TOKEN` | Bearer token nếu API cấu hình giá trị này |

Mở `Mo_Demo.cmd` trong phiên đã nạp biến. Kiểm tra trạng thái kết nối, chạy một cặp CSV, tải ZIP và xác minh `score_run_id` trong hai manifest khớp nhau. Có thể chạy `python tests/smoke_deploy.py --score ... --labels ... --as-of ...` trong cùng phiên để kiểm tra qua hostname. Kiểm tra một yêu cầu thiếu service token bị Access từ chối trước khi cấp token cho người dùng. [Tùy chọn token của cloudflared](https://developers.cloudflare.com/tunnel/reference/tunnel-tokens/)

## 5. Lịch sử, backup và rollback

`docker compose exec -T worker zenml pipeline runs list` xem các pipeline đã chạy. `docker compose exec -T worker python -m mlops_registry status` đọc champion trực tiếp từ Registry. So số phiên bản với `/healthz` và manifest của lô mới. Khi triển khai ZenML Dashboard riêng, dùng ZenML Server cùng phiên bản, cài thành phần server và dùng SQLite bền vững hoặc backend được ZenML hỗ trợ. Kết nối worker vào server nội bộ rồi cấu hình stack Local Orchestrator với artifact store có quyền ghi. [ZenML Local Orchestrator](https://docs.zenml.io/stacks/stack-components/orchestrators/local) · [Triển khai ZenML Server](https://docs.zenml.io/deploying-zenml/deploying-zenml) · [Quy trình MLflow Registry](https://mlflow.org/docs/latest/ml/model-registry/workflow/)

Rollback model có điều kiện theo phiên bản đang phục vụ. Ví dụ chuyển từ bản 2 về bản 1 và gửi một lô mới để xác nhận. Lưu bản lịch sử `model_transitions` cùng volume để đánh giá cũ giữ đúng trạng thái sau rollback.

```bash
docker compose exec -T worker python -m mlops_registry rollback 1 --expect 2
docker compose exec -T worker python -m mlops_registry status
curl -fsS http://127.0.0.1:8080/healthz
```

Trước khi backup SQLite, dừng các tiến trình ghi dữ liệu. Dùng đúng tổ hợp tệp Compose của VPS cho mọi lệnh. Khi Jenkins đã tạo `.env.image`, thêm `--env-file .env --env-file .env.image` trước tên lệnh Compose để giữ đúng image sau deploy.

```bash
umask 077
mkdir -p backups
docker compose stop api worker mlflow
docker compose run --rm -T --no-deps --entrypoint tar api -czf - -C /var/lib/telco . > backups/state.tgz
docker compose run --rm -T --no-deps --entrypoint tar mlflow -czf - -C /var/lib/mlflow . > backups/tracking.tgz
sha256sum backups/state.tgz backups/tracking.tgz > backups/SHA256SUMS
tar -tzf backups/state.tgz | head
tar -tzf backups/tracking.tgz | head
docker compose up -d --no-build
```

Bản state có job, ZIP, bundle cache, snapshot nhãn, trạng thái rollback và ZenML. Bản tracking có SQLite và dữ liệu artifact local. Nếu dùng R2, lưu thêm bản sao object theo prefix theo quy trình backup bucket. Bảo vệ bản backup như dữ liệu nguồn.

Khôi phục thử trên project Compose cô lập, với volumes mới và cổng loopback khác. So hash trước khi giải nén. Khi quay lại project vận hành, chọn trước thời điểm dừng và khôi phục hai bản cùng lần sao lưu.

```bash
sha256sum -c backups/SHA256SUMS
TELCO_HTTP_PORT=18082 docker compose -p telco-restore config --quiet
docker compose -p telco-restore run --rm -T --no-deps --entrypoint sh api -ec 'test -z "$(ls -A /var/lib/telco)"; tar -xzf - -C /var/lib/telco' < backups/state.tgz
docker compose -p telco-restore run --rm -T --no-deps --entrypoint sh mlflow -ec 'test -z "$(ls -A /var/lib/mlflow)"; tar -xzf - -C /var/lib/mlflow' < backups/tracking.tgz
TELCO_HTTP_PORT=18082 docker compose -p telco-restore up -d --no-build
curl -fsS http://127.0.0.1:18082/healthz
python3 tests/smoke_deploy.py --url http://127.0.0.1:18082 --verify-job <SCORE_JOB_ID>
```

Để rollback bản ứng dụng, chọn tag image đã kiểm chứng còn trên VPS. Giữ `TELCO_TRACKING_IMAGE` ở bản dùng cho schema SQLite hiện hành và thay image API/worker qua Compose. Sau khi health qua, ghi tag cũ vào `.env.image` để dùng cho lần khởi động sau.

```bash
TELCO_IMAGE=telco-churn:<KNOWN_GOOD_GIT_SHA> docker compose --env-file .env --env-file .env.image up -d --no-build --no-deps api worker
curl -fsS http://127.0.0.1:8080/healthz
docker inspect --format '{{.Config.Image}} {{.Image}}' "$(docker compose ps -q api)"
```

## 6. Jenkins

Đặt Jenkins controller trong mạng quản trị. Dùng agent Linux nhãn `linux-docker`, có Docker Engine, Compose, Git, Bash, SSH và uv 0.13.17. Kết nối repo qua Multibranch Pipeline đọc `Jenkinsfile`. Tạo hai credentials `telco-vps-ssh` dạng SSH private key và `telco-vps-known-hosts` dạng Secret file chứa khóa máy chủ xác minh ngoài băng. Cài SSH Agent Plugin. User SSH cần quyền dùng Docker trên VPS, còn VPS cần được bootstrap bằng các tệp Compose ở cùng revision cấu hình trước lượt deploy đầu. [Jenkinsfile](https://www.jenkins.io/doc/book/pipeline/jenkinsfile/) · [SSH Agent Plugin](https://www.jenkins.io/doc/pipeline/steps/ssh-agent/)

Stage **Test** tạo fixture tổng hợp và chạy kiểm thử API, ZenML, MLflow và hồi quy. Stage **Build** tạo tag bằng Git SHA. Khi bật tham số `DEPLOY` trên `main`, stage **Deploy** stream image qua SSH để `docker image load` trên VPS rồi cập nhật API/worker. Chọn `COMPOSE_MODE`, `DEPLOY_DIR`, `VPS_HOST`, `DEPLOY_USER`, `TELCO_HTTP_PORT` khớp cấu hình máy chủ. Stage **Smoke test VPS** gọi loopback qua SSH. Công cụ deploy ghi `.env.image` sau khi API khỏe, và thử đưa API/worker trở về tag trước nếu health thất bại. Đối chiếu log build, tag đã chạy và `/healthz` trước khi đưa dữ liệu thật vào.

Google Drive là nguồn tùy chọn. Luồng pilot sử dụng CSV qua API và chưa bật adapter Drive.

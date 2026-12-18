# Pipeline MLOps Telco Churn

Ứng dụng Windows khởi động worker Python ngay trên máy. Worker đọc lô từ thư mục `Mlops/demo_jobs/`, ghi kết quả theo kỳ và huấn luyện lại LightGBM khi đạt điều kiện.

## Luồng vận hành

```mermaid
flowchart LR
    History["CSV lịch sử đầy đủ đặc trưng và Churn"] --> App
    Input["CSV khách hàng và ngày chốt"] --> App["Ứng dụng Windows"]
    Labels["CSV nhãn thực tế cho lô đã chấm"] --> App
    App --> Queue[("Mlops/demo_jobs/<br/>input.csv và request.json")]
    Queue --> Worker["Worker Python local<br/>Nhận yêu cầu và kiểm tra lô"]
    Worker -->|INIT_TRAIN| Train["LightGBM CPU<br/>Train / Validation / Test"]
    Train -->|Đạt AP và Recall trên Test| Models[("Mlops/models/<br/>Gói model và phiên bản đang dùng")]
    Train --> Output
    Models --> Worker

    Worker -->|SCORE| Score["Dự đoán churn, tính PSI<br/>và mô phỏng S0–S5"]
    Score --> Runs[("Mlops/runs/<br/>Dự đoán, đặc trưng và kết quả từng kỳ")]
    Worker -->|EVALUATE| Evaluate["Ghép nhãn với dự đoán đã lưu<br/>Tính AP, Recall và độ phủ nhãn"]
    Runs --> Evaluate
    Evaluate --> Decision["Cổng chất lượng và retrain"]
    Decision -->|Ứng viên đạt chuẩn| Models
    Decision --> Runs
    Runs --> Output[("Mlops/demo_jobs/<br/>status.json và result.zip")]
    Output --> View["Windows · Hiển thị và tải kết quả"]
```

Job `init_train` dùng CSV lịch sử có nhãn để chia phân tầng 60/20/20 theo seed 42. Worker chọn ngưỡng theo F1 trên Validation, kiểm tra Test, lưu CSV tham chiếu và kích hoạt bản đầu tiên. ZIP ghi chỉ số từng tập và phiên bản đã tạo. Model đã hoạt động được bảo vệ khỏi yêu cầu khởi tạo khác. [Hướng dẫn gửi CSV khởi tạo](API_LOCAL.md)

## Điều kiện huấn luyện lại

```mermaid
flowchart TD
    Start["Đã nhận nhãn cho một lô đã chấm"] --> Ready{"Nhãn phủ 100%, đủ hai lớp<br/>và ít nhất 50 ca churn?"}
    Ready -->|Chưa| Wait["Chờ đủ nhãn"]
    Ready -->|Có| Drop{"AP hoặc Recall giảm<br/>hơn 0,05 so với baseline?"}
    Drop -->|Không| Keep["Giữ model đang dùng"]
    Drop -->|Có| Active{"Lô từng được chấm bởi<br/>model đang dùng?"}
    Active -->|Không| Archive["Lưu báo cáo của phiên bản trước"]
    Active -->|Có| Window{"Có ít nhất 2 kỳ đã đủ nhãn<br/>và đủ dữ liệu huấn luyện?"}
    Window -->|Chưa| Keep
    Window -->|Có| Candidate["Huấn luyện ứng viên bằng kỳ trước<br/>Kiểm định trên kỳ mới nhất đủ điều kiện"]
    Candidate --> Compare{"Cả AP và Recall đều bằng hoặc cao hơn,<br/>ít nhất một chỉ số tăng?"}
    Compare -->|Không| Keep
    Compare -->|Có| Activate["Lưu gói model mới<br/>Cập nhật active_release.json"]
```

- **Dự đoán và drift:** Với ít nhất 100 khách Internet hợp lệ, PSI từ 0,20 trở lên tạo cảnh báo cho đặc trưng hoặc điểm churn. Cảnh báo PSI xuất hiện ngay sau khi chấm lô. Cổng retrain sử dụng kết quả đối chiếu nhãn.
- **Theo dõi theo kỳ:** Ghép theo `customerID` và `as_of`. Cột `as_of` trong tệp nhãn là ngày chốt đã dùng khi chấm lô. Phiên bản đã chấm được giữ trong kết quả đánh giá.
- Worker dùng CPU để chấm điểm và huấn luyện lại. Báo cáo ứng viên ghi thiết bị thực tế đã dùng.

## Chạy demo

1. Với thư mục dữ liệu mới, mở app, chọn CSV lịch sử có nhãn và bấm **Khởi tạo mô hình gốc**. Chờ app hiển thị phiên bản và chỉ số Test.
2. Mở [Mo_Demo.cmd](../Mo_Demo.cmd). Ứng dụng tự khởi động worker. Bấm **Dự đoán & kiểm tra drift** cho tệp `predict_*.csv`, sau đó chọn đúng lô đã chấm và bấm **Đối chiếu nhãn** cho tệp `labels_*.csv`. Hai tệp mẫu nằm trong [app_test_batches](../app_test_batches) (hoặc giải nén từ [app_test_batches.zip](../samples/app_test_batches.zip)).
3. Chọn ngày chốt theo giá trị `as_of` trong tệp nhãn. Với dữ liệu mẫu hiện có, cặp mang tên `2026-12-12` dùng ngày chốt **2026-12-09**. Hai cặp còn lại dùng ngày trong tên tệp.

Đối chiếu cấu hình với [worker local](../src/local_worker.py), [ứng dụng Windows](../src/desktop_app.py) và [hướng dẫn dự án](../README.md).

## Luồng VPS

App Windows gửi CSV tới FastAPI qua Cloudflare Tunnel và NGINX. Job chấm trả `score_run_id` cùng số phiên bản model. Job nhãn chọn đúng lô đó để worker đối chiếu. ZenML ghi lịch sử pipeline, MLflow lưu run và alias `champion`, còn Evidently bổ sung báo cáo chất lượng và drift vào ZIP. Worker lưu nguồn, dự đoán, đặc trưng, nhãn và artifact theo SHA-256. Compose chạy bằng kho local hoặc dùng R2 theo cấu hình.

Với volume mới, `telco_init_train` chạy trên worker `--mlops`, đăng ký model đầu tiên và gắn alias `champion` trước khi chuyển trạng thái sẵn sàng chấm.

Xem [hợp đồng API](API_LOCAL.md), [sơ đồ VPS](kien-truc-mlops-telco-churn-vps.drawio) và [runbook VPS](RUNBOOK_VPS.md).

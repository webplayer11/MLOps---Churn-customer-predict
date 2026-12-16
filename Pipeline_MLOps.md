# Pipeline MLOps Telco Churn

Ứng dụng Windows gửi và nhận lô qua Google Drive. Notebook Colab thực hiện dự đoán, tính PSI, đối chiếu nhãn và huấn luyện lại LightGBM khi đạt điều kiện.

## Luồng vận hành

```mermaid
flowchart LR
    Data["CSV Telco gốc"] --> Train["Colab · TRAIN<br/>Huấn luyện và xem chỉ số"]
    Train --> Release["Colab · DEMO<br/>Đóng gói model và manifest"]
    Release --> Models[("Drive · models/<br/>Gói model và phiên bản đang dùng")]

    Input["CSV khách hàng và ngày chốt"] --> App["Ứng dụng Windows"]
    Labels["CSV nhãn thực tế cho lô đã chấm"] --> App
    App --> Queue[("Drive · demo_jobs/<br/>input.csv và request.json")]
    Queue --> Worker["Colab · Nhận yêu cầu và kiểm tra lô"]
    Models --> Worker

    Worker -->|SCORE| Score["Dự đoán churn, tính PSI<br/>và mô phỏng S0–S5"]
    Score --> Runs[("Drive · runs/<br/>Dự đoán, đặc trưng và kết quả từng kỳ")]
    Worker -->|EVALUATE| Evaluate["Ghép nhãn với dự đoán đã lưu<br/>Tính AP, Recall và độ phủ nhãn"]
    Runs --> Evaluate
    Evaluate --> Decision["Cổng chất lượng và retrain"]
    Decision -->|Ứng viên đạt chuẩn| Models
    Decision --> Runs
    Runs --> Output[("Drive · demo_jobs/<br/>status.json và result.zip")]
    Output --> View["Windows · Hiển thị và tải kết quả"]
```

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
- **Thiết bị:** LightGBM chấm điểm bằng CPU của Colab. Khi retrain, notebook ưu tiên GPU nếu runtime hỗ trợ và ghi thiết bị thực tế đã dùng trong báo cáo ứng viên.

## Chạy demo

1. Khi cần tạo phiên bản ban đầu, chạy [notebook huấn luyện](Telco_Churn_Local.ipynb) với `TRAIN` để xem kết quả và `DEMO` để phát hành gói model.
2. Chạy [notebook xử lý](Telco_Churn_Monitoring_Demo_Colab.ipynb) trên Colab với Google Drive gắn tại `My Drive/Mlops`. Giữ ô nhận yêu cầu chạy trong buổi demo.
3. Mở [Mo_Demo.cmd](Mo_Demo.cmd), chọn cùng thư mục Drive và dùng các cặp tệp trong [app_test_batches](app_test_batches). Bấm **Dự đoán & kiểm tra drift** cho tệp `predict_*.csv`, sau đó chọn đúng lô đã chấm và bấm **Đối chiếu nhãn** cho tệp `labels_*.csv`.
4. Chọn ngày chốt theo giá trị `as_of` trong tệp nhãn. Với dữ liệu mẫu hiện có, cặp mang tên `2026-12-12` dùng ngày chốt **2026-12-09**. Hai cặp còn lại dùng ngày trong tên tệp.

Đối chiếu cấu hình với [notebook Colab](Telco_Churn_Monitoring_Demo_Colab.ipynb), [ứng dụng Windows](desktop_app.py) và [hướng dẫn dự án](README.md).

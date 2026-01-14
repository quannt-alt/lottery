Dự đoán chẵn/lẻ chữ số cuối giải đặc biệt

Xử lý dữ liệu: Từ JSON mỗi ngày, chỉ quan tâm đến giải Đặc biệt. Tách chữ số cuối của số này (0–9) và chuyển thành nhãn parity: 0 nếu chẵn, 1 nếu lẻ. Mỗi bản ghi dữ liệu là một ngày duy nhất, gồm cột date và label=parity (0/1). Có thể kèm thêm các thông tin khác của ngày (nhưng không dùng dữ liệu tương lai) để làm feature nếu cần.

Feature engineering: Các feature chủ yếu thể hiện xu hướng chẵn/lẻ trong lịch sử:

Tần suất chẵn/lẻ: Ví dụ đếm số lần (hoặc tỉ lệ) chữ số cuối giải ĐB là chẵn trong 7, 14, 30 ngày gần nhất, hoặc trung bình số ngày gần đây có kết quả chẵn.

Chuỗi lịch sử: Nhị phân kết quả chẵn/lẻ của vài ngày liền trước (is_even_t_minus1, is_even_t_minus2, …) để bắt xu hướng gần.

Feature động lực: Ví dụ hiệu số hoặc tỉ số giữa tần suất chẵn và lẻ trong cửa sổ thời gian nhất định.

Thông tin thời gian: (nếu có) ví dụ dấu hiệu ngày đầu tuần/cuối tuần, nhưng do XSMB quay hàng ngày nên ít ý nghĩa.
Các feature chỉ dùng dữ liệu của ngày trước đó để tính, đảm bảo không dùng thông tin giá trị giải đặc biệt của ngày cần dự đoán.

Mô hình và huấn luyện: Đây là bài toán phân lớp nhị phân (label 0/1). Tương tự kịch bản 1, chia dữ liệu theo thứ tự thời gian. Huấn luyện model dự đoán xác suất P(“chẵn”) hoặc P(“lẻ”) trên lịch sử. Mô hình thích hợp có thể là LightGBM/XGBoost, RandomForest hoặc đơn giản nhất là Logistic Regression. Chọn loss hàm binary cross-entropy (hoặc log-loss). Đánh giá sử dụng walk‑forward validation giống trên: ví dụ train D1–D1000, test D1001–D1030, rồi dịch cửa sổ và lặp lại. Việc giữ thứ tự thời gian trong split đảm bảo không có leakage từ tương lai.

Dự đoán hàng ngày: Mỗi ngày sau khi có kết quả ĐB của ngày hôm trước, cập nhật lịch sử và tính lại feature đến ngày hiện tại. Đưa feature vào mô hình cố định để dự đoán xác suất chẵn/lẻ của ngày hôm nay. Ví dụ, mô hình output P(label=1) tức xác suất chữ số cuối lẻ, hoặc P(chẵn). Ghi log kết quả dự đoán cùng xác suất tương ứng.

Đánh giá & retraining: Định kỳ (ví dụ 30 ngày) tiến hành backtest walk-forward trên tập dữ liệu gần nhất, đo các metric phù hợp như độ chính xác (accuracy), AUC, F1 của dự đoán chẵn/lẻ, so sánh với baseline đơn giản (ví dụ random 50/50 hoặc luôn đoán lớp có tỷ lệ cao nhất). Nếu thấy hiệu suất giảm (kém baseline, drift), tiến hành retrain tương tự: huấn luyện lại trên toàn bộ dữ liệu mới nhất. Như kịch bản 1, không dùng dữ liệu của ngày định dự đoán trong quá trình tạo feature và không update model liên tục để tránh học noise.
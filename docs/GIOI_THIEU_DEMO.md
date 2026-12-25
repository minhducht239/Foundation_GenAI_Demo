# Phần mở đầu – Demo Tấn công và Phòng thủ Đối kháng (Nhóm 10)

## 1. Giới thiệu bài toán

Mạng nơ-ron sâu (DNN) hiện đạt độ chính xác gần với con người trong nhận dạng ảnh, văn bản, giọng nói và đồ thị, và đã được đưa vào các hệ thống quan trọng như xe tự hành, nhận diện khuôn mặt hay phát hiện mã độc. Tuy vậy, các mô hình này **rất nhạy với nhiễu có chủ đích**. Chỉ cần cộng một lượng nhiễu δ mà mắt người gần như không nhận ra vào ảnh x, mô hình đã có thể phân loại sai. Mẫu bị sửa như vậy gọi là **mẫu đối kháng (adversarial example)**:

> x′ = x + δ, với ‖δ‖ₚ ≤ ε và x′ ∈ [0,1]ᵈ, sao cho F(x′) ≠ y (không mục tiêu) hoặc F(x′) = t (có mục tiêu)

Mối nguy này đã xảy ra ngoài thực tế: miếng dán RP2 khiến biển STOP bị đọc thành "Speed Limit 45" (tỉ lệ thành công 100% ở dạng poster), kính in 3D giúp kẻ gian mạo danh người khác trước hệ thống nhận diện khuôn mặt, và một bộ phát hiện mã độc Android đạt 97% độ chính xác vẫn bị qua mặt.

Các mối đe dọa được phân tích theo **ba trục**:
- **Giai đoạn:** đầu độc dữ liệu khi huấn luyện (*poisoning*) và né tránh khi triển khai (*evasion*).
- **Tri thức của kẻ tấn công:** white-box, gray-box và black-box.
- **Tính đặc hiệu:** tấn công có mục tiêu và không mục tiêu.

Ở phía phòng thủ có bốn nhóm: che giấu gradient (*gradient masking*), tối ưu bền vững (*robust optimization*, tiêu biểu là huấn luyện đối kháng – AT), thanh lọc đầu vào (*purification*) và phát hiện (*detection*). Kết luận của phần lý thuyết là **không có phương pháp phòng thủ nào giải quyết được mọi tấn công** ("no single panacea"). Vì vậy cần **phòng thủ theo chiều sâu (defense-in-depth)** và phải chấp nhận đánh đổi giữa độ chính xác và độ bền vững.

## 2. Mục tiêu đề tài (phần demo)

Phần demo **kiểm chứng bằng thực nghiệm** các luận điểm của phần lý thuyết:

1. **Chứng minh lỗ hổng:** một mô hình CNN chuẩn đạt độ chính xác cao trên ảnh sạch vẫn sụp đổ dưới nhiễu ε = 8/255 mà mắt người không thấy.
2. **So sánh các họ tấn công** đã trình bày: dựa trên gradient (FGSM, BIM, PGD), dựa trên tối ưu (C&W, DeepFool), black-box qua transfer, UAP và trigger kiểu backdoor.
3. **Đánh giá phòng thủ thuộc nhiều nhóm khác nhau:** PGD-AT (robust optimization), bit-depth reduction và spatial smoothing (purification), Feature Squeezing (detection).
4. **Định lượng trade-off:** clean accuracy, robust accuracy, ASR, kích thước nhiễu (L∞/L2) và tỉ lệ báo nhầm (FPR) của detector.
5. **Định hướng mở rộng** sang RNN/LSTM trên văn bản (IMDB), đúng như phần "Hướng phát triển" của báo cáo.

## 3. Thiết lập thực nghiệm

| Hạng mục | Giá trị |
|---|---|
| Dữ liệu | CIFAR-10 (đánh giá trên 500 ảnh test, DeepFool/C&W trên 100 ảnh) |
| Mô hình | ResNet: bản Standard và bản PGD-AT (5 bước, 10 epoch) |
| Threat model chính | White-box, untargeted, L∞, ε = 8/255, α = 2/255, 10 bước |
| Metric | Clean/Robust Acc, ASR, mean L∞/L2, TPR/FPR/F1/AUC của detector, thời gian chạy |
| Mã nguồn | `src/attacks.py`, `src/attacks_extra.py`, `src/defenses.py`, `src/trainer.py`, `scripts/eval_metrics.py` |

## 4. Kịch bản demo (gợi ý trình bày)

| Bước | Nội dung | Thông điệp | Số liệu |
|---|---|---|---|
| 1 | Ảnh sạch, ảnh FGSM/PGD/DeepFool và nhiễu ×10 (`demo_single.py`) | Nhiễu không nhìn thấy nhưng nhãn đổi | — |
| 2 | Tấn công mô hình Standard | DNN rất dễ vỡ | Clean 89.4%, PGD 0%, FGSM 4.4% |
| 3 | C&W và DeepFool | Tấn công tối ưu cho nhiễu nhỏ nhất | C&W ASR 100% với L2 chỉ 0.27, so với PGD khoảng 1.40 |
| 4 | Transfer và UAP | Kẻ tấn công không cần biết gradient vẫn tấn công được | UAP: acc còn 38.8%; transfer AT→Std ASR 36% |
| 5 | PGD-AT | Robust optimization có hiệu quả | PGD: 0% → 38.4% |
| 6 | Trade-off | Bền vững phải trả giá bằng độ chính xác | Clean 89.4% → 68.8% |
| 7 | Feature Squeezing | Detection đơn lẻ còn yếu | TPR 0.81, FPR 0.71, AUC ≈ 0.60 |
| 8 | Tổng kết | Cần defense-in-depth (AT + purification/detection) | — |

## 5. Giới hạn cần nói rõ khi trình bày
- Chưa có **AutoAttack** hay **adaptive attack (BPDA/EOT)**, nên robust accuracy của PGD-AT có thể bị đánh giá cao hơn thực tế.
- Trigger backdoor mới chỉ được **gắn lúc test**, chưa đầu độc tập huấn luyện. Vì vậy chưa phải một thí nghiệm poisoning đúng nghĩa.
- Ngưỡng của detector (0.35) đang cố định, chưa được chọn trên tập validation.
- Mới dừng ở ảnh với CNN. Mở rộng sang text với BiLSTM theo `ke-hoach-adversarial-defense-rnn.md` là bước tiếp theo.

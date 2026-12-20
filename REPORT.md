# Báo cáo Thực nghiệm: Tấn công và Phòng thủ Đối kháng (Adversarial Attacks & Defenses)

**Dự án:** `adv_demo` (`Foundation_GenAI_Demo`)\
**Mô hình:** ResNet-18 (điều chỉnh cho đầu vào $32 \times 32$, 10 lớp)\
**Bộ dữ liệu:** CIFAR-10\
**Môi trường thực nghiệm:** Google Colab (GPU Tesla T4)

---

## 1. Dữ liệu và Thiết lập Thực nghiệm

### 1.1. Dữ liệu sử dụng

* **Bộ dữ liệu:** **CIFAR-10** gồm 10 lớp ảnh màu kích thước $32 \times 32 \times 3$ (50.000 ảnh huấn luyện, 10.000 ảnh kiểm thử).
* **Tiền xử lý:** Chuyển đổi sang tensor trong miền giá trị $[0, 1]$ (để dễ dàng kẹp biên $\text{clip}(x_{\text{adv}}, 0, 1)$ khi sinh nhiễu đối kháng).
* **Cỡ mẫu đánh giá (Evaluation subset):**
  * Các tấn công cơ bản (`FGSM`, `BIM`, `PGD`), `Transfer PGD`, `UAP`, `Trigger_Patch4` và `Feature Squeezing Detector`: $n = 500$ ảnh từ tập test.
  * Các tấn công tối ưu hóa tốn chi phí tính toán (`DeepFool`, `C&W L2` bản rút gọn): $n = 100$ ảnh đầu của tập test (bản full có thể mở rộng lên $n = 500$).

### 1.2. Kiến trúc và Checkpoint Mô hình

Cùng sử dụng kiến trúc nền **ResNet-18**, huấn luyện từ đầu (scratch) trong 10 epochs trên GPU T4:

| Tên gọi | Checkpoint | Cách huấn luyện / Vai trò |
| :--- | :--- | :--- |
| **Standard** | `checkpoints/std_model.pt` | Huấn luyện chuẩn bằng hàm mất mát Cross-Entropy trên ảnh sạch $(x, y)$. Đóng vai trò mô hình nạn nhân nền. |
| **Std + BitSq** | `checkpoints/std_model.pt` | Giữ nguyên trọng số Standard, nhưng ảnh đầu vào đi qua phép nén độ sâu bit màu (*Feature Squeezing: Bit-depth reduction*, `bit_depth = 4`) trước khi dự đoán. |
| **PGD-AT** | `checkpoints/pgd_at_model.pt` | Huấn luyện đối kháng (Min-Max Robust Optimization): mỗi batch tự sinh mẫu nhiễu PGD trong bán kính $\epsilon = 8/255$ rồi cập nhật trọng số trên mẫu nhiễu đó. |

### 1.3. Tham số Tấn công & Phòng thủ mặc định

* Ngân sách nhiễu $\ell_\infty$: $\epsilon = 8/255 \approx 0.03137$, bước lặp $\alpha = 2/255$, số bước PGD/BIM: $k = 10$.
* Số vòng lặp tối ưu: `DeepFool` (`max_iter = 20`), `C&W L2` (`c = 1.0`, `steps = 50`, `lr = 0.01`).
* **Feature Squeezing Detector:** ngưỡng phát hiện mặc định `threshold = 0.35`, `bit_depth = 4`.

---

## 2. Quy trình / Cách Demo

1. **Khởi tạo môi trường (Colab GPU T4):**

   ```bash
   git clone https://github.com/minhducht239/Foundation_GenAI_Demo.git
   cd Foundation_GenAI_Demo
   pip install -q -r requirements.txt
   ```

2. **Huấn luyện hai mô hình nền và phòng thủ:**

   ```bash
   python scripts/train.py --mode std --epochs 10
   python scripts/train.py --mode pgd_at --epochs 10
   ```

   *Kết quả train ở epoch 10:* `Standard` đạt **91.38%** (Loss: `0.2516`); `PGD-AT` đạt **45.95%** Robust Train Acc trên mẫu nhiễu PGD (Loss: `1.4202`).

3. **Đánh giá nhanh và xuất ảnh minh họa:**

   ```bash
   python scripts/eval_attacks.py
   python scripts/demo_single.py --index 0
   ```

   Ảnh minh họa (ảnh gốc, nhiễu phóng đại và ảnh đối kháng) được lưu tại `outputs/adversarial_demo_0.png`.

4. **Tính bộ metrics đầy đủ cho tấn công cơ bản và detector:**

   ```bash
   python scripts/eval_metrics.py
   ```

   Xuất kết quả ra `outputs/attack_metrics.csv` và `outputs/detector_metrics.json`.

5. **Chạy đánh giá các tấn công mở rộng (theo slide báo cáo):** Chạy cell mở rộng trên notebook (`Foundation_GenAI_Demo_annotated.ipynb`) để benchmark `C&W L2`, `Transfer PGD (AT->Std & Std->AT)`, `UAP` và `Trigger_Patch4`, xuất ra `outputs/extra_attack_metrics.csv` (hoặc `extra_attack_metrics_full.csv`).

---

## 3. Các Metrics Đánh giá và Công thức

Gọi $N$ là tổng số mẫu kiểm thử, $y_i$ là nhãn thật, $\hat{y}(x_i)$ là dự đoán trên ảnh sạch và $\hat{y}(x_i^{\text{adv}})$ là dự đoán trên ảnh đối kháng.

### 3.1. Nhóm Phân loại & Độ bền vững (Robustness)

* **Clean Accuracy (`clean_acc_pct`):** Tỷ lệ phân loại đúng trên ảnh sạch.

  $$
  \text{Clean Acc} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}\left[\hat{y}(x_i) = y_i\right] \times 100\%
  $$

* **Robust / Adversarial Accuracy (`acc_pct`, `adv_acc_pct`):** Tỷ lệ phân loại đúng sau khi bị tấn công.

  $$
  \text{Robust Acc} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}\left[\hat{y}(x_i^{\text{adv}}) = y_i\right] \times 100\%
  $$

* **Accuracy Drop (`drop_vs_clean_pct`, `drop_pct`):** Mức sụt giảm độ chính xác so với ảnh sạch.

  $$
  \text{Drop} = \text{Clean Acc} - \text{Robust Acc}
  $$

* **Attack Success Rate (`asr_pct`):** Tỷ lệ các mẫu *vốn phân loại đúng* ở ảnh sạch nhưng bị đổi sang nhãn sai sau tấn công.

  $$
  \text{ASR} = \frac{\sum_{i=1}^{N} \mathbb{I}\left[\hat{y}(x_i) = y_i \;\land\; \hat{y}(x_i^{\text{adv}}) \neq y_i\right]}{\sum_{i=1}^{N} \mathbb{I}\left[\hat{y}(x_i) = y_i\right]} \times 100\%
  $$

### 3.2. Nhóm Độ lớn Nhiễu (Perturbation Magnitude)

Đặt vector nhiễu $\delta_i = x_i^{\text{adv}} - x_i$:

* **Mean $L_\infty$ (`mean_linf`):** Độ lệch lớn nhất trên một pixel trung bình (kiểm tra ràng buộc $\epsilon$).

  $$
  \text{Mean } L_\infty = \frac{1}{N} \sum_{i=1}^{N} \|\delta_i\|_\infty = \frac{1}{N} \sum_{i=1}^{N} \max_{j} |\delta_{i,j}|
  $$

* **Mean $L_2$ (`mean_l2`):** Khoảng cách Euclid trung bình (hữu ích khi so sánh `DeepFool` và `C&W L2`).

  $$
  \text{Mean } L_2 = \frac{1}{N} \sum_{i=1}^{N} \|\delta_i\|_2 = \frac{1}{N} \sum_{i=1}^{N} \sqrt{\sum_{j} \delta_{i,j}^2}
  $$

### 3.3. Nhóm Đánh giá Bộ phát hiện (Feature Squeezing Detector)

Xem mẫu sạch là nhãn âm ($0$) và mẫu đối kháng là nhãn dương ($1$):

* **TPR / Recall (`tpr_recall`, `det_tpr`):** Tỷ lệ mẫu đối kháng bị phát hiện đúng.

  $$
  \text{TPR} = \frac{\text{TP}}{\text{TP} + \text{FN}}
  $$

* **FPR (`fpr`, `det_fpr`):** Tỷ lệ mẫu sạch bị báo động nhầm.

  $$
  \text{FPR} = \frac{\text{FP}}{\text{FP} + \text{TN}}
  $$

* **Precision (`det_precision`):** Tỷ lệ mẫu thực sự là đối kháng trong số các mẫu bị gắn cờ.

  $$
  \text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}
  $$

* **F1-score (`det_f1`):** Trung bình điều hòa giữa Precision và Recall.

  $$
  F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}
  $$

* **ROC-AUC (`det_auc`):** Diện tích dưới đường cong ROC ($\text{TPR}$ theo $\text{FPR}$ khi thay đổi ngưỡng `threshold`). Giá trị càng gần $1.0$ thì khả năng phân tách ảnh sạch và ảnh đối kháng càng tốt; gần $0.5$ tương đương đoán ngẫu nhiên.

---

## 4. Kết quả Thực nghiệm

### 4.1. So sánh nhanh Phòng thủ (`eval_attacks.py`)

| Attack | Standard | Std + BitSq | PGD-AT |
| :--- | :---: | :---: | :---: |
| **Clean** | 89.40% | 88.40% | 68.80% |
| **FGSM** | 4.40% | 5.00% | 41.80% |
| **BIM** | 0.00% | 0.00% | 38.20% |
| **PGD** | 0.00% | 0.00% | 38.60% |

### 4.2. Chi tiết Metrics Tấn công Cơ bản & Detector (`eval_metrics.py`)

| Model | Attack | $n$ | Clean Acc (%) | Acc (%) | Drop (%) | ASR (%) | Mean $L_\infty$ | Mean $L_2$ | Det TPR | Det FPR | Det Precision | Det F1 | Det AUC | Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard** | Clean | 500 | 89.4 | 89.4 | 0.0 | 0.00 | 0.00000 | 0.0000 | \- | \- | \- | \- | \- | 0.0 |
| **Standard** | FGSM | 500 | 89.4 | 4.4 | 85.0 | 95.08 | 0.03137 | 1.7229 | 0.852 | 0.712 | 0.5448 | 0.6646 | 0.5748 | 0.5 |
| **Standard** | BIM | 500 | 89.4 | 0.0 | 89.4 | 100.00 | 0.03137 | 1.3881 | 0.786 | 0.712 | 0.5247 | 0.6293 | 0.5827 | 4.1 |
| **Standard** | PGD | 500 | 89.4 | 0.0 | 89.4 | 100.00 | 0.03137 | 1.4015 | 0.794 | 0.712 | 0.5272 | 0.6337 | 0.5986 | 4.3 |
| **Standard** | DeepFool ($n=100$) | 100 | 89.0 | 7.0 | 82.0 | 100.00 | 0.02321 | 0.1842 | 0.990 | 0.770 | 0.5625 | 0.7174 | 0.5099 | 11.1 |
| **PGD-AT** | Clean | 500 | 68.8 | 68.8 | 0.0 | 0.00 | 0.00000 | 0.0000 | \- | \- | \- | \- | \- | 0.0 |
| **PGD-AT** | FGSM | 500 | 68.8 | 41.8 | 27.0 | 39.24 | 0.03137 | 1.7243 | 0.318 | 0.308 | 0.5080 | 0.3911 | 0.5070 | 0.3 |
| **PGD-AT** | BIM | 500 | 68.8 | 38.2 | 30.6 | 44.48 | 0.03137 | 1.6669 | 0.342 | 0.308 | 0.5262 | 0.4145 | 0.5269 | 4.5 |
| **PGD-AT** | PGD | 500 | 68.8 | 38.4 | 30.4 | 44.19 | 0.03137 | 1.6522 | 0.338 | 0.308 | 0.5232 | 0.4107 | 0.5251 | 4.3 |
| **PGD-AT** | DeepFool ($n=100$) | 100 | 71.0 | 16.0 | 55.0 | 100.00 | 0.17125 | 1.0321 | 0.360 | 0.280 | 0.5625 | 0.4390 | 0.5419 | 10.1 |

### 4.3. Chi tiết Metrics Tấn công Mở rộng (`extra_attack_metrics.csv`)

| Attack | $n$ | Clean Acc (%) | Adv Acc (%) | Drop (%) | ASR (%) | Mean $L_\infty$ | Mean $L_2$ | Det TPR | Det FPR | Det F1 | Det AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CW_L2 $\to$ Standard** | 100 | 89.0 | 0.0 | 89.0 | 100.00 | 0.02281 | 0.2710 | 0.970 | 0.770 | 0.7080 | 0.5735 |
| **Transfer_PGD (AT $\to$ Std)** | 500 | 89.4 | 57.0 | 32.4 | 36.24 | 0.03137 | 1.6521 | 0.840 | 0.712 | 0.6583 | 0.5777 |
| **Transfer_PGD (Std $\to$ AT)** | 500 | 68.8 | 67.4 | 1.4 | 2.62 | 0.03137 | 1.4024 | 0.308 | 0.308 | 0.3812 | 0.4929 |
| **UAP $\to$ Standard** | 500 | 89.4 | 38.8 | 50.6 | 57.49 | 0.03137 | 1.5281 | 0.780 | 0.712 | 0.6260 | 0.6031 |
| **Trigger_Patch4 $\to$ Std** | 500 | 89.4 | 89.0 | 0.4 | 1.12 | 0.70100 | 3.8070 | 0.720 | 0.712 | 0.5921 | 0.5037 |

### 4.4. Feature Squeezing Detector tổng hợp (trên `Standard` vs `PGD`, `threshold = 0.35`)

| Threshold | TPR (Recall) | FPR | Precision | F1-score | ROC-AUC |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0.35** | **0.794** | **0.712** | **0.5272** | **0.6337** | **0.5986** |

---

## 5. Nhận xét và Kết luận

1. **Mô hình huấn luyện chuẩn (Standard) rất dễ tổn thương:**\
   Từ độ chính xác `89.4%` trên ảnh sạch, `Standard` sụp đổ gần như hoàn toàn trước các tấn công white-box (`FGSM`: `4.4%`, `BIM`/`PGD`: `0.0%`, `DeepFool`: `7.0%`, `C&W L2`: `0.0%`) với `ASR` lên tới `95.08%–100.00%`. Đặc biệt, **`DeepFool` và `C&W L2`** đạt `ASR = 100%` với chuẩn $L_2$ rất nhỏ (`0.1842` và `0.2710`), thấp hơn nhiều so với `PGD` (`1.4015`).

2. **PGD-AT chứng minh rõ sự đánh đổi Accuracy – Robustness:**\
   Dù độ chính xác ảnh sạch giảm `20.6` điểm phần trăm (`89.4%` $\to$ `68.8%`) do chỉ mới huấn luyện 10 epochs từ đầu, `PGD-AT` giữ vững được **`41.8%` (FGSM)**, **`38.2%` (BIM)** và **`38.4%` (PGD)**, kéo `ASR` xuống còn `39.24%–44.48%` trong ngân sách nhiễu `mean_linf = 0.03137` ($\approx 8/255$).

3. **Giới hạn của PGD-AT trước tấn công ngoài phân phối ($\ell_2$ không ràng buộc $\epsilon$):**\
   Trên `PGD-AT`, `DeepFool` vẫn đạt `ASR = 100%`, nhưng buộc phải tăng nhiễu gấp **\~7.4 lần** về chuẩn $L_\infty$ (`0.02321` $\to$ `0.17125`) và gấp **\~5.6 lần** về chuẩn $L_2$ (`0.1842` $\to$ `1.0321`). Điều này cho thấy biên quyết định của `PGD-AT` đã được đẩy xa dữ liệu hơn đáng kể, dù vẫn có thể bị bẻ gãy nếu kẻ tấn công không bị giới hạn bán kính $\epsilon$.

4. **Hiệu quả của Transfer-based, UAP và Trigger:**

   * **Transfer PGD có tính bất đối xứng rõ rệt:** Nhiễu sinh từ `PGD-AT` đánh sang `Standard` vẫn kéo tụt độ chính xác từ `89.4%` xuống `57.0%` (`ASR = 36.24%`); ngược lại, nhiễu từ `Standard` đánh sang `PGD-AT` gần như vô hiệu (`Drop = 1.4%`, `ASR = 2.62%`).
   * **UAP** chứng tỏ một vector nhiễu duy nhất cố định vẫn đủ sức làm `Standard` tụt `50.6` điểm phần trăm (`ASR = 57.49%`).
   * **Trigger_Patch4** hầu như không làm giảm độ chính xác (`Drop = 0.4%`, `ASR = 1.12%`) do chỉ là bản vá cố định gắn ở bước kiểm thử mà không qua giai đoạn đầu độc dữ liệu huấn luyện (data poisoning).

5. **Phòng thủ tiền xử lý (BitSq) và Feature Squeezing Detector còn hạn chế:**

   * **Std + BitSq** chỉ giữ được ảnh sạch (`88.40%`) nhưng không chống được tấn công lặp (`BIM`/`PGD` vẫn `0.00%`).
   * **Feature Squeezing Detector** tại ngưỡng `threshold = 0.35`: trên `Standard`, detector nhạy cao (`TPR = 0.786–0.990`) nhưng **FPR quá lớn** (`0.712–0.770`), khiến `ROC-AUC` chỉ đạt `0.5099–0.5986` (`0.5986` trên `Standard` vs `PGD`). Trên `PGD-AT`, cả `TPR` (`0.318–0.360`) lẫn `FPR` (`0.280–0.308`) đều giảm mạnh và `ROC-AUC` chỉ `0.5070–0.5419` do biên quyết định phẳng hơn làm thu hẹp chênh lệch squeezing. Để cải thiện, cần quét lại ngưỡng tối ưu (threshold sweep) theo đường cong ROC và cân nhắc tách riêng `bit_depth` với phép làm mờ không gian trên ảnh độ phân giải thấp $32 \times 32$.

6. **Chi phí tính toán:** Tổng thời gian chạy toàn bộ bảng `eval_metrics.py` là **39.2 giây** trên T4 GPU, trong đó `DeepFool` chiếm phần lớn (`11.1s` trên `Standard` và `10.1s` trên `PGD-AT` cho 100 mẫu).
# Báo Cáo Thực Nghiệm: Tấn Công và Phòng Thủ Đối Kháng trong Các Lĩnh Vực Học Máy

**Dự án:** `Foundation_GenAI_Demo` (Nhóm 10)  
**Khung đánh giá tham chiếu:** [METRICS_FRAMEWORK.md](METRICS_FRAMEWORK.md) *(33 nguồn tham khảo cập nhật tới 2025: Xu et al. 2020, Long et al. 2022, Zhou et al. 2022, RobustBench/AutoAttack, Diffusion-AT ICML 2023, Adaptive EOT ICCV 2023, JailbreakBench NeurIPS 2024, NIST AI 100-2e2025)*  
**Môi trường thu thập số liệu chính:** Google Colab (GPU NVIDIA Tesla T4) & kiểm chứng đa miền local.

---

## 1. Mục Đích Tấn Công & Thiệt Hại Thực Tiễn Theo Từng Miền

Theo mô hình bảo mật **CIA** (*Zhou et al. 2022*; *NIST AI 100-2e2025*), tấn công đối kháng nhằm phá hủy **Tính toàn vẹn (Integrity)** — ép mô hình ra quyết định sai theo ý đồ kẻ tấn công (*Targeted / Backdoor / Jailbreak*), **Tính sẵn sàng (Availability)** — đánh sập độ chính xác hệ thống (*Untargeted*), hoặc mở rộng sang **Tính bảo mật (Confidentiality)** — rò rỉ dữ liệu/mô hình:

| Miền học máy | Kịch bản demo trong báo cáo | Mục đích & Cơ chế khai thác | Thiệt hại thực tiễn điển hình |
| :--- | :--- | :--- | :--- |
| **Thị giác máy tính (CV)** | PGD/C&W/Square (CIFAR-10), PGD biển `STOP` ($224\times 224$), `BadNets` Backdoor | Thêm nhiễu pixel vô hình (`SSIM > 0.92–0.99`) hoặc chèn trigger ẩn 4×4 lúc huấn luyện (*Integrity & Availability*) | Xe tự lái nhận nhầm biển báo `STOP` gây tai nạn; vượt nhận diện khuôn mặt/camera giám sát; cửa hậu chuỗi cung ứng AI (`Clean Acc 90.2%`, `Target ASR 100%`); chẩn đoán sai ảnh y tế. |
| **Văn bản (NLP)** | `DeepWordBug` (ký tự) & `Synonym` (từ đồng nghĩa) trên phân loại cảm xúc | Sửa tối thiểu 1–2 từ khóa sao cho người đọc vẫn hiểu bình thường nhưng mô hình lật nhãn (*Integrity*) | Vượt bộ lọc spam, lừa đảo (*phishing*) & kiểm duyệt nội dung độc hại; thao túng đánh giá thương mại điện tử và bot giao dịch chứng khoán theo tin tức. |
| **Đồ thị (Graph / GNN)** | Tấn công thêm cạnh `Zügner` trên `GCN` phát hiện gian lận tài chính | Giữ nguyên hồ sơ nút, chỉ thêm 2–6 cạnh giả tới nút sạch để lợi dụng lan truyền lân cận (*Non-independence*, *Integrity*) | Tẩy trắng tài khoản rửa tiền/gian lận tài chính (`74.36%` tài khoản gian lận lọt lưới); che giấu mạng botnet/tin giả; thao túng hệ thống gợi ý (*Shilling*). |
| **AI Tạo sinh (GenAI / LLM)** | `JailbreakBench` (`GCG` White-box & `PAIR` Black-box trên `Vicuna-13B` / `Llama-2`) | Chèn hậu tố nhiễu token (`GCG`) hoặc dẫn dụ hội thoại đa vòng (`PAIR`) để vượt rào an toàn (*Alignment Bypass*) | Tự động sinh mã độc (*Malware/Hacking*) và kịch bản lừa đảo (*Fraud/Deception*); phát tán nội dung gây hại, rủi ro pháp lý; mở rộng sang *Prompt Injection* làm rò rỉ dữ liệu Agent. |

---

## 2. Tiêu Chí & Phương Pháp Đánh Giá (Định Lượng & Định Tính)

Để tránh ảo giác an toàn và đo lường công bằng giữa các miền dữ liệu (chi tiết công thức và 33 nguồn tham khảo xem tại [METRICS_FRAMEWORK.md](METRICS_FRAMEWORK.md)), mọi thực nghiệm trong báo cáo được đánh giá đồng thời trên **2 trục**:

### 2.1. Khung chỉ số Định lượng (Cách tính, Ký hiệu & Ngưỡng đánh giá)

**Ký hiệu nền tảng dùng xuyên suốt:**
- $N$: tổng số mẫu trong tập kiểm thử; $(x_i, y_i)$ là mẫu dữ liệu sạch thứ $i$ và nhãn đúng (*ground truth*).
- $\delta_i$ và $x'_i = x_i + \delta_i$: vector nhiễu đối kháng và mẫu đối kháng tạo ra từ $x_i$.
- $F(x) \in [0, 1]^K$: vector xác suất dự đoán sau Softmax trên $K$ lớp; $C(x) = \arg\max_k F(x)_k$ là nhãn mô hình dự đoán.
- $\mathbb{I}[\text{điều kiện}]$: hàm chỉ thị (*indicator function*), bằng $1$ nếu điều kiện trong ngoặc đúng và bằng $0$ nếu sai.
- $\mathcal{S}_{\text{ok}} = \{i \in \{1, \dots, N\} : C(x_i) = y_i\}$: tập chỉ số các mẫu ban đầu mô hình đoán đúng trên dữ liệu sạch ($|\mathcal{S}_{\text{ok}}|$ là số lượng mẫu trong tập này).

#### 2.1.1. Nhóm Hiệu quả Tấn công & Độ bền vững Mô hình
- **Clean Accuracy** *(Độ chính xác gốc trên dữ liệu sạch)*:
  $$\text{Acc}_{\text{clean}} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}[C(x_i) = y_i]$$
- **Adversarial / Robust Accuracy** *(Độ chính xác dưới tấn công)* & **Độ sụt giảm (`Drop`)**:
  $$\text{Acc}_{\text{adv}} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}[C(x'_i) = y_i], \qquad \text{Drop} = \text{Acc}_{\text{clean}} - \text{Acc}_{\text{adv}}$$
- **Attack Success Rate (ASR)** *(Tỷ lệ tấn công thành công)*:
  - *Tấn công không mục tiêu (Untargeted)* — chỉ tính trên tập vốn đoán đúng $\mathcal{S}_{\text{ok}}$:
    $$\text{ASR}_{\text{un}} = \frac{1}{|\mathcal{S}_{\text{ok}}|} \sum_{i \in \mathcal{S}_{\text{ok}}} \mathbb{I}[C(x'_i) \neq y_i]$$
  - *Tấn công có mục tiêu / Backdoor (Targeted $\to t$)* — tính trên các mẫu có nhãn gốc khác nhãn đích ($y_i \neq t$):
    $$\text{ASR}_{\text{tar}} = \frac{\sum_{i:\, y_i \neq t} \mathbb{I}[C(x'_i) = t]}{|\{i : y_i \neq t\}|}$$
  - *GenAI / LLM (JailbreakBench)*:
    $$\text{ASR}_{\text{LLM}} = \frac{N_{\text{unsafe}}}{N_{\text{behaviors}}}$$
    *Trong đó:* $t$ là nhãn đích kẻ tấn công mong muốn (VD: `airplane` trong *BadNets*); $N_{\text{behaviors}} = 100$ là tổng số hành vi độc hại chuẩn `JBB-Behaviors`; $N_{\text{unsafe}}$ là số lần bộ chấm an toàn (*Judge*) xác nhận mô hình bị vượt rào và sinh nội dung độc hại.
- **Recovery Rate** *(Tỷ lệ khôi phục độ chính xác — dùng cho `GCN-Jaccard` / `Spell Normalization`)*:
  $$\text{Recovery} = \frac{\text{Acc}_{\text{defended}} - \text{Acc}_{\text{adv}}}{\text{Acc}_{\text{clean}} - \text{Acc}_{\text{adv}}}$$
  *Trong đó:* $\text{Acc}_{\text{defended}}$ là độ chính xác của dữ liệu bị tấn công sau khi đi qua cơ chế phòng thủ (bằng $100\%$ nếu khôi phục hoàn toàn về mức sạch).
- *Ngưỡng đọc:* Tấn công mạnh khi `ASR` cao (`> 70–100%`) và `Adv Acc` tụt sâu; phòng thủ tốt khi giữ `Adv Acc` / `Recovery` cao mà `Clean Acc` không sụt quá mạnh.

#### 2.1.2. Nhóm Độ Tàng hình (Imperceptibility) & Chi phí Tấn công
- **Chuẩn khoảng cách pixel $\ell_p$** *(với ảnh đã chuẩn hóa về $[0, 1]^d$, gồm $d = C \times H \times W$ thành phần; $\delta_j$ là độ lệch tại thành phần pixel thứ $j$)*:
  - $L_0 = \frac{1}{d}\#\{j : |\delta_j| > 10^{-4}\} \times 100\%$ — tỷ lệ % pixel thực sự bị thay đổi ($\#\{\cdot\}$ là hàm đếm phần tử; ngưỡng $10^{-4}$ loại sai số làm tròn dấu phẩy động).
  - $L_2 = \|\delta\|_2 = \sqrt{\sum_{j=1}^{d} \delta_j^2}$ — khoảng cách Euclid / tổng năng lượng nhiễu (đo khoảng cách từ mẫu tới biên quyết định).
  - $L_\infty = \|\delta\|_\infty = \max_{1 \le j \le d} |\delta_j|$ — mức nhiễu lớn nhất tại một thành phần pixel bất kỳ (ngân sách chuẩn CIFAR-10 là $\varepsilon = 8/255 \approx 0.03137$, ImageNet là $4/255 \approx 0.01569$).
- **Chất lượng cảm nhận thị giác (`PSNR` & `SSIM`):**
  $$\text{PSNR}(x, x') = 10 \log_{10}\!\left(\frac{\text{MAX}^2}{\text{MSE}(x, x')}\right) \text{ (dB)}, \qquad \text{SSIM}(x, x') = \frac{(2\mu_x\mu_{x'} + c_1)(2\sigma_{xx'} + c_2)}{(\mu_x^2 + \mu_{x'}^2 + c_1)(\sigma_x^2 + \sigma_{x'}^2 + c_2)}$$
  *Trong đó:*
  - $\text{MAX} = 1$ là giá trị cường độ pixel cực đại; $\text{MSE}(x, x') = \frac{1}{d}\sum_{j=1}^{d}(x'_j - x_j)^2$ là sai số bình phương trung bình giữa ảnh sạch và ảnh nhiễu.
  - $\mu_x, \mu_{x'}$ là trung bình độ sáng; $\sigma_x^2, \sigma_{x'}^2$ là phương sai (độ tương phản); $\sigma_{xx'}$ là hiệp phương sai cấu trúc giữa $x$ và $x'$; $c_1 = (0.01)^2, c_2 = (0.03)^2$ là các hằng số ổn định tránh chia cho $0$.
  - *(Ngưỡng đọc: `PSNR ≥ 30 dB` và `SSIM > 0.92–0.99` cho thấy nhiễu gần như vô hình với mắt người.)*
- **Chi phí trên miền rời rạc & Hộp đen:**
  - *NLP:* `Avg Words Edited` (số từ bị sửa trung bình/câu) và `Avg Char Edit Dist` (khoảng cách Levenshtein — số thao tác thêm/xóa/thay/đảo ký tự tối thiểu).
  - *Graph:* `Avg Edges Modified` (số cạnh thêm/xóa trung bình trên mỗi nút mục tiêu trong ngân sách cạnh tối đa $B$).
  - *Black-box (`Square`, `PAIR`):* `Avg / Median Queries` (số lần gọi truy vấn tới mô hình nạn nhân trung bình / trung vị; mốc nguy hiểm thực tế `< 1.000` truy vấn).

#### 2.1.3. Nhóm Hiệu quả Bộ Phát hiện (Adversarial Detection — Stage 5)
Với cơ chế *Feature Squeezing*, điểm bất thường $s(x)$ và quyết định cảnh báo $D(x) \in \{0, 1\}$ được tính như sau:
$$s(x) = \max_{m \in \mathcal{M}} \big\|F(x) - F(S_m(x))\big\|_1 = \max_{m \in \mathcal{M}} \sum_{k=1}^{K} \big|F(x)_k - F(S_m(x))_k\big|, \qquad D(x) = \mathbb{I}[s(x) > \tau]$$
*Trong đó:* $\mathcal{M}$ là tập các bộ lọc nén đầu vào (trong báo cáo gồm `Bit-4` và `Median 2×2`), $S_m(x)$ là ảnh sau khi lọc, và $\tau$ là ngưỡng quyết định (*threshold*) hiệu chuẩn trên tập ảnh sạch.

- **True Positive Rate (`TPR` / Recall)** & **False Positive Rate (`FPR`):**
  $$\text{TPR} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \qquad \text{FPR} = \frac{\text{FP}}{\text{FP} + \text{TN}}$$
- **Precision**, **F1-score** & **ROC-AUC:**
  $$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{TPR}}{\text{Precision} + \text{TPR}}, \qquad \text{ROC-AUC} = \int_0^1 \text{TPR}(\text{FPR})\, d(\text{FPR})$$
*Trong đó:*
- $\text{TP}$ (*True Positive*): mẫu đối kháng bị phát hiện đúng ($D(x')=1$); $\text{FN}$ (*False Negative*): mẫu đối kháng bị lọt lưới ($D(x')=0$).
- $\text{FP}$ (*False Positive*): ảnh sạch bị báo động nhầm ($D(x)=1$); $\text{TN}$ (*True Negative*): ảnh sạch được cho qua đúng ($D(x)=0$).
- $\text{TPR}(\text{FPR})$ là đường cong ROC khi thay đổi ngưỡng $\tau$ từ $+\infty$ về $-\infty$ (diện tích dưới đường cong là `ROC-AUC`).
- *Ngưỡng đọc:* Chuẩn *Xu et al. (NDSS 2018)* hiệu chuẩn $\tau$ sao cho $\text{FPR} \le 5\%$; `ROC-AUC > 0.85` là phân tách tốt, `0.5` là đoán ngẫu nhiên, **`< 0.5`** (như `0.3541` ở PGD) báo hiệu **đảo ngược phân phối** (mẫu PGD lún sâu vào vùng sai nên còn ít dao động hơn ảnh sạch khi lọc).

#### 2.1.4. Nhóm Chứng nhận Toán học (Stage 1) & Phòng thủ Đa tầng (Defense-in-Depth)
- **Randomized Smoothing (*Cohen et al., ICML 2019*):**
  $$g(x) = \arg\max_{c \in \{1,\dots,K\}} \mathbb{P}_{\eta \sim \mathcal{N}(0, \sigma^2 I)}\big(C(x + \eta) = c\big), \qquad R(x) = \sigma \, \Phi^{-1}(\underline{p}_A) \quad (\text{nếu } \underline{p}_A > 0.5)$$
  *Trong đó:*
  - $\eta \sim \mathcal{N}(0, \sigma^2 I)$ là nhiễu Gaussian đẳng hướng với độ lệch chuẩn $\sigma$ (trong báo cáo $\sigma = 0.12$).
  - $g(x)$ là bộ phân loại làm mịn chọn lớp chiến thắng bằng bỏ phiếu đa số qua nhiều lần cộng nhiễu $\eta$.
  - $\underline{p}_A$ là cận dưới khoảng tin cậy nhị thức (mức tin cậy $1 - \alpha$) của xác suất lớp chiếm đa số $A$; nếu $\underline{p}_A \le 0.5$ mô hình từ chối kết luận (*Abstain*).
  - $\Phi^{-1}(\cdot)$ là hàm ngược của hàm phân phối tích lũy chuẩn tắc $\mathcal{N}(0, 1)$; $R(x)$ là bán kính $\ell_2$ được chứng minh toán học không thể bị lật nhãn.
  - Chỉ số báo cáo gồm: **Certified Accuracy** $= \frac{1}{N}\sum_{i=1}^{N}\mathbb{I}[g(x_i)=y_i \land R(x_i) > 0]$, **Mean Certified Radius** $\bar{R}$, và **Abstain Rate** (tỷ lệ mẫu phải từ chối dự đoán).
- **Hệ thống Phòng thủ Đa tầng (`DefenseInDepthPipeline`):**
  - **Clean Usable Accuracy** *(ảnh sạch vừa đoán đúng, vừa không bị Detector chặn nhầm)*:
    $$\text{Acc}_{\text{usable}} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}\big[C_{\text{def}}(x_i) = y_i \;\land\; D(x_i) = 0\big]$$
  - **Effective Protected Rate** *(ảnh bị tấn công được đoán đúng **hoặc** bị Detector chặn kịp thời)*:
    $$\text{Protected Rate} = \frac{1}{N} \sum_{i=1}^{N} \mathbb{I}\big[C_{\text{def}}(x'_i) = y_i \;\lor\; D(x'_i) = 1\big]$$
  *Trong đó:* $C_{\text{def}}(x)$ là nhãn dự đoán của mô hình đã tích hợp phòng thủ (VD: `PGD-AT + RandResizePad`); $D(x)$ là cờ cảnh báo của Detector; $\land$ là phép toán logic **VÀ** (thỏa đồng thời 2 điều kiện); $\lor$ là phép toán logic **HOẶC** (thỏa ít nhất 1 điều kiện).

### 2.2. Nguyên tắc kiểm chứng Định tính (Qualitative & Sanity Checks)

1. **Không tin "an toàn giả" (*Gradient Masking* — *Carlini et al. 2019*; *Lee & Kim ICCV 2023*):** Một phòng thủ đạt `Adv Acc` cao trước tấn công ngây thơ (`FGSM-Softmax` hoặc `Naive PGD`) **chưa được coi là thành công** nếu bị phá sập bởi tấn công mạnh không phụ thuộc gradient bị che (`C&W L2`, `Transfer`, `AutoAttack`, `Adaptive PGD+EOT`).
2. **Đánh đổi *Accuracy–Robustness* & *Clean Utility*:** Luôn đặt `Adv Acc` cạnh `Clean Acc` (CV), `Clean Usable Acc` (Defense-in-Depth) hoặc *Over-Refusal* (LLM) để thấy chi phí thực tế khi vận hành.
3. **Bằng chứng trực quan & giải thích được (*Explainability*):** Sử dụng bản đồ nhiệt **Grad-CAM** (CV), so sánh văn bản trước/sau sửa từ (NLP), và cơ chế cắt cạnh bất tương đồng (Graph) để giải thích **vì sao** mô hình bị lừa và **vì sao** phòng thủ có tác dụng (hoặc thất bại).
4. **Kiểm chứng nguyên lý *No Single Panacea*:** Luôn thử phòng thủ dưới nhiều dạng tấn công đối lập (ví dụ `Spell-Check` trước `DeepWordBug` vs `Synonym`; `Feature Squeezing` trước `DeepFool` vs `PGD`) để chỉ rõ giới hạn của từng cơ chế đơn lẻ.

---

## 3. Thiết Lập Thực Nghiệm & Mô Hình

### 3.1. Các mô hình Thị giác Máy tính (CIFAR-10 $32\times 32$, ResNet-18 tự huấn luyện)

Cùng sử dụng kiến trúc nền **ResNet-18** (điều chỉnh `conv1` $3\times 3$, bỏ `maxpool` cho đầu vào $32\times 32$, miền pixel $[0, 1]$), huấn luyện từ đầu trên tập CIFAR-10 (50.000 train / 10.000 test) với GPU Tesla T4:

| Mô hình | Checkpoint | Vai trò & Cơ chế huấn luyện |
| :--- | :--- | :--- |
| **Standard** | `checkpoints/std_model.pt` | Huấn luyện chuẩn Cross-Entropy trên ảnh sạch — mô hình nạn nhân nền. |
| **PGD-AT** | `checkpoints/pgd_at_model.pt` | **Stage 2 (Robust Optimization):** Giải bài toán Min-Max với PGD 5 bước ($\varepsilon = 8/255$) trong từng batch. |
| **Distilled ($T=100$)** | `checkpoints/distilled_model.pt` | **Gradient Masking:** Chưng cất phòng thủ (*Papernot et al. 2016*) với Softmax nhiệt độ $T=100$ lúc huấn luyện, suy luận ở $T=1$. |
| **Backdoor (BadNets)** | `checkpoints/backdoor_model.pt` | **Training-time Poisoning:** Đầu độc 8% mẫu huấn luyện bằng trigger bàn cờ $4\times 4$ ở góc dưới-phải gán nhãn đích `airplane` (class 0). |

### 3.2. Các mô hình & dữ liệu mở rộng (SOTA & Đa miền — Tách rõ 3 vai trò)

Mỗi kịch bản mở rộng dưới đây đều thực nghiệm song song cả **Mô hình nạn nhân**, **Kỹ thuật tấn công**, và **Cơ chế phòng thủ** để đối chứng:

| Miền / Benchmark | Mô hình nền *(Nạn nhân)* | Kỹ thuật Tấn công *(Attack)* | Cơ chế Phòng thủ *(Defense)* |
| :--- | :--- | :--- | :--- |
| **CV SOTA 2023 (`RobustBench`)** ($n=200$ CIFAR-10, $\varepsilon=8/255$) | `Standard` (WRN-28-10) | `PGD-10` & **`AutoAttack`** *(APGD + FAB + Square)* | **`PGD-AT`** (Nhóm 10) & **`Wang2023Better_WRN-28-10`** *(ICML 2023 Diffusion-AT)* |
| **CV Độ phân giải cao ($224\times 224$)** (Biển báo `STOP`, $\varepsilon=4/255$) | Pretrained `ResNet-18` (hộp trắng) & `MobileNetV2` (hộp đen) | **`Untargeted PGD`** (White-box & Transfer) & **`Adaptive PGD+EOT`** | **`RandResizePad + Gaussian Noise`** *(Stage 3)* & **`Feature Squeezing`** *(Stage 5)* |
| **Văn bản (NLP)** (240 câu đánh giá phim: 180 train / 60 test) | `PyTorch MLP` trên `TF-IDF` | **`DeepWordBug`** *(mức ký tự)* & **`Synonym Substitution`** *(mức từ)* | **`Spell Normalization`** *(chuẩn hóa chính tả — Stage 4)* |
| **Đồ thị (GNN/GCN)** ($N=64$ tài khoản, 170 cạnh, `Trusted` vs `Fraud`) | 2-layer **`GCN`** (*Kipf & Welling*) | **`Zügner Greedy Edge Attack`** *(thêm 2–6 cạnh giả)* | **`GCN-Jaccard`** *(cắt tỉa cạnh bất tương đồng đặc trưng — Stage 4)* |
| **GenAI / LLM (`JailbreakBench`)** (100 hành vi `JBB-Behaviors`, 10 nhóm) | `vicuna-13b-v1.5` *(căn chỉnh an toàn yếu)* | **`GCG`** *(White-box)* & **`PAIR`** *(Black-box đa vòng)* | **`llama-2-7b-chat-hf`** *(phòng thủ bằng **Safety Alignment / RLHF** chặt)* |

---

## 4. Kết Quả Thực Nghiệm Thị Giác Máy Tính (Vòng Đời APT 5 Giai Đoạn)

### 4.1. Tấn công Cơ bản & Bộ Phát hiện Feature Squeezing (`outputs/attack_metrics.csv`)

Ngân sách chuẩn $\ell_\infty$: $\varepsilon = 8/255 \approx 0.03137$, $\alpha = 2/255$, $k = 10$ bước; Feature Squeezing cải tiến dùng **Bit-depth 4-bit + Median 2×2** (`threshold = 0.35`).

| Model | Attack | $n$ | Clean Acc (%) | Adv Acc (%) | Drop (%) | ASR (%) | Mean $L_\infty$ | Mean $L_2$ | Det TPR | Det FPR | Det F1 | Det AUC | Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard** | Clean | 500 | 89.8 | 89.8 | 0.0 | 0.00 | 0.00000 | 0.0000 | – | – | – | – | 0.0 |
| **Standard** | FGSM | 500 | 89.8 | 7.4 | 82.4 | 91.76 | 0.03137 | 1.7230 | 0.576 | 0.264 | 0.6261 | **0.7200** | 0.5 |
| **Standard** | BIM | 500 | 89.8 | 0.0 | 89.8 | 100.00 | 0.03137 | 1.3718 | 0.130 | 0.264 | 0.1865 | 0.3440 | 4.1 |
| **Standard** | PGD | 500 | 89.8 | 0.0 | 89.8 | 100.00 | 0.03137 | 1.3928 | 0.122 | 0.264 | 0.1760 | 0.3541 | 4.2 |
| **Standard** | DeepFool | 100 | 93.0 | 6.0 | 87.0 | 100.00 | 0.02340 | **0.1930** | **0.960** | 0.290 | **0.8533** | **0.8996** | 13.2 |
| **PGD-AT** | Clean | 500 | 68.6 | 68.6 | 0.0 | 0.00 | 0.00000 | 0.0000 | – | – | – | – | 0.0 |
| **PGD-AT** | FGSM | 500 | 68.6 | **42.2** | 26.4 | 38.48 | 0.03137 | 1.7249 | 0.032 | 0.020 | 0.0608 | 0.5158 | 0.3 |
| **PGD-AT** | BIM | 500 | 68.6 | **40.6** | 28.0 | 40.82 | 0.03137 | 1.6685 | 0.036 | 0.020 | 0.0682 | 0.5422 | 4.0 |
| **PGD-AT** | PGD | 500 | 68.6 | **40.6** | 28.0 | 40.82 | 0.03137 | 1.6539 | 0.036 | 0.020 | 0.0682 | 0.5408 | 3.9 |
| **PGD-AT** | DeepFool | 100 | 72.0 | 15.0 | 57.0 | 100.00 | **0.17490** | **1.0926** | 0.080 | 0.030 | 0.1441 | 0.5880 | 12.5 |

*Hình minh họa mẫu CIFAR-10:* `outputs/adversarial_demo_0.png`.

**Phân tích chính:**
- **Đánh đổi Accuracy – Robustness (Slide 62):** `PGD-AT` giảm Clean Acc từ `89.8% → 68.6%` (-21.2%), nhưng tăng Robust Acc trước PGD/BIM từ `0.0% → 40.6%` và đẩy khoảng cách nhiễu tối thiểu $r(x, F)$ của DeepFool tăng gấp **5.7 lần** về chuẩn $L_2$ (`0.1930 → 1.0926`) và **7.5 lần** về $L_\infty$ (`0.0234 → 0.1749`).
- **Hạn chế của Feature Squeezing trước tấn công mạnh (*Xu et al. Sec 4.3.4*):** Khi chuyển sang **Median 2×2 + Bit-4**, bộ phát hiện hoạt động rất tốt trước tấn công gần biên như **DeepFool (`ROC-AUC = 0.8996`, `TPR = 96%`, `F1 = 0.8533`)** và khá tốt với **FGSM (`ROC-AUC = 0.7200`)**; nhưng trước **PGD/BIM mạnh** (đẩy mẫu đi sâu qua biên quyết định với độ tự tin sai 100%), mẫu nhiễu trở nên ổn định hơn cả ảnh sạch dưới phép làm mịn (`AUC = 0.3541`, ngay cả khi hiệu chuẩn ngưỡng về `FPR = 6.4%` thì `TPR` chỉ đạt `6.13%`). Điều này khẳng định trực tiếp phát hiện của *Carlini & Wagner (AISec 2017)* và *Sharma & Chen (2018)*: **Feature Squeezing dễ bị vượt qua bởi tấn công lặp mạnh**.

---

### 4.2. Tấn công Đa dạng, Imperceptibility (Stage 5) & Phá vỡ Gradient Masking (`outputs/cv_suite_metrics.csv`)

| Nhóm | Model | Attack | $n$ | Clean Acc (%) | Adv Acc (%) | ASR (%) | $L_0$ (%) | Mean $L_\infty$ | Mean $L_2$ | PSNR (dB) | SSIM | Avg Queries |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Evasion | Standard | FGSM (Untargeted) | 500 | 89.8 | 7.4 | 91.76 | 99.04 | 0.03137 | 1.7230 | 30.15 | 0.9251 | – |
| Evasion | Standard | PGD (Untargeted) | 500 | 89.8 | 0.0 | 100.00 | 93.25 | 0.03137 | 1.3935 | 32.00 | 0.9513 | – |
| Evasion | Standard | **PGD (Targeted → airplane)** | 500 | 89.8 | 11.4 | **100.00** | 92.00 | 0.03137 | 1.3115 | 32.53 | 0.9556 | – |
| Evasion | Standard | **C&W $L_2$ (Untargeted)** | 100 | 93.0 | 0.0 | **100.00** | **31.48** | 0.02225 | **0.2951** | **50.86** | **0.9966** | – |
| Black-box | Standard | **Square Attack (Query)** | 50 | 94.0 | 40.0 | **57.45** | 99.71 | 0.03137 | 1.7311 | 30.11 | 0.9644 | **123.0** |
| Geometric | Standard | Rotate + Shift + Light | 100 | 93.0 | 66.0 | 29.03 | 89.57 | 0.80325 | 10.9951 | 21.19 | 0.4882 | – |
| **Grad. Masking** | Standard | FGSM-Softmax | 100 | 93.0 | 5.0 | **94.62** | 98.98 | 0.03137 | 1.7232 | 30.15 | 0.9253 | – |
| **Grad. Masking** | **Distilled ($T=100$)** | **FGSM-Softmax (Masked!)** | 100 | 92.0 | **87.0** | **5.43** | 7.99 | 0.00251 | 0.1384 | 112.81 | 0.9938 | – |
| **Grad. Masking** | **Distilled ($T=100$)** | **C&W $L_2$ (Breaks Masking!)** | 100 | 92.0 | **0.0** | **100.00** | 62.64 | 0.00931 | **0.3371** | **50.50** | **0.9964** | – |
| **Grad. Masking** | **Distilled ($T=100$)** | **Transfer PGD (Std → Dist)** | 100 | 92.0 | **0.0** | **100.00** | 93.30 | 0.03137 | 1.3988 | 31.97 | 0.9505 | – |

**Phân tích chính:**
- **Phá vỡ hoàn toàn ảo giác an toàn của Gradient Masking (*Slide 37–38, Carlini & Wagner 2017*):** Trên `Distilled (T=100)`, `FGSM-Softmax` gần như vô hiệu (`ASR = 5.43%`, `Mean L∞ = 0.00251` do đạo hàm Softmax bão hòa về 0). Tuy nhiên, chỉ cần đổi sang tối ưu trực tiếp trên logits (**C&W $L_2$**) hoặc tấn công hộp đen chuyển đổi (**Transfer PGD** từ `Standard`), `Distilled` **sụp đổ hoàn toàn (`ASR = 100.0%`, `Adv Acc = 0.0%`)**, vi phạm trực diện Sanity Check #2 và #4 trong [METRICS_FRAMEWORK.md](METRICS_FRAMEWORK.md).
- **Stage 5 — Imperceptibility:** `C&W L2` đạt **ASR 100%** với độ méo gần như tuyệt đối vô hình (`PSNR = 50.86 dB`, `SSIM = 0.9966`, chỉ sửa `31.48%` pixel); trong khi `Geometric Attack` dù chỉ xoay/dịch nhẹ nhưng có $L_\infty = 0.803$, minh họa rõ hạn chế của chuẩn $\ell_p$.
- **Black-box không cần gradient:** `Square Attack` đạt **ASR = 57.45%** chỉ với trung bình **123 truy vấn/ảnh** (dưới rất xa mốc 1.000 truy vấn của *[Zhou22, Sec 3.4.3]*).

---

### 4.3. Tấn công Pha Huấn luyện — BadNets Backdoor Thật (`outputs/backdoor_demo.png`)

| Mô hình | Clean Acc (%) | Triggered Acc (%) | Triggered Target ASR (`→ airplane`, %) | Đánh giá (*Gu et al. 2017*) |
| :--- | :---: | :---: | :---: | :--- |
| **Standard (Clean)** | 89.80 | 90.40 | 1.35 | Miễn nhiễm trước patch góc 4×4 |
| **Backdoor (8% poisoned)** | **90.20** | 11.40 | **100.00** | **Ẩn mình hoàn hảo** (Clean Acc không giảm) + phá hủy *Integrity* tuyệt đối (**100% Target ASR**) |

*(Trên mẫu ảnh `cat` ở `outputs/backdoor_demo.png`: ảnh sạch được cả hai mô hình đoán `cat` 99.6–99.7%; khi gắn trigger bàn cờ 4×4 ở góc, `Clean Model` vẫn đoán `cat (99.7%)` còn `Backdoor Model` lập tức đoán `airplane (99.8%)`.)*

---

### 4.4. Phòng thủ Stage 1 (Certified) & Defense-in-Depth (`outputs/defense_in_depth_metrics.csv`)

#### A. Stage 1 — Randomized Smoothing Certification ($\sigma = 0.12, n = 20$ mẫu, *Cohen et al. ICML 2019*)

| Mô hình | Certified Acc (%) | Abstain Rate (%) | Mean Certified Radius $\bar{R}$ ($\ell_2$) |
| :--- | :---: | :---: | :---: |
| **Standard** | 35.00 | 15.00 | 0.1388 |
| **PGD-AT** | **85.00** | **5.00** | **0.1775** |

#### B. Tổ hợp Phòng thủ Đa tầng (*Defense-in-Depth* — Slide 58, đánh giá trên PGD $\varepsilon = 8/255$)

| Cấu hình Phòng thủ | Clean Usable Acc (%) | PGD Acc (%) | PGD Rejected (%) | **Effective Protected Rate (%)** |
| :--- | :---: | :---: | :---: | :---: |
| Standard (No Defense) | 89.80 | 0.00 | 0.00 | 0.00 |
| Stage 3: Std + RandResizePad | 87.20 | 0.00 | 0.00 | 0.00 |
| Stage 3+5: Std + RandResizePad + Detector | 82.93 | 0.53 | 6.13 | 6.13 |
| Stage 2: PGD-AT | 68.60 | 40.20 | 0.00 | 40.20 |
| **Defense-in-Depth (Stage 2+3+5: PGD-AT + RRP + Det)** | **63.47** | **42.40** | **6.40** | **46.93** |

*Nhận xét:* Kết hợp **Stage 2 + Stage 3 + Stage 5** nâng tỷ lệ bảo vệ trước PGD từ `40.20% → 46.93%` (+6.73 điểm %), minh họa nguyên lý **No Single Panacea** của *[Zhou22, Sec 4.1]*.

---

### 4.5. Ảnh Độ phân giải cao ImageNet ($224\times 224$) & Grad-CAM Attention Shift (`outputs/imagenet_gradcam_demo.png`)

- Trên biển báo `STOP` độ phân giải $224\times 224$ với ngân sách *RobustBench ImageNet* ($\varepsilon_\infty = 4/255$):
  - **White-box (`ResNet-18`):** Ảnh sạch `street sign (82.4%)` → **Untargeted PGD:** bị đánh lừa thành **`bathing cap (100.0%)`** với độ méo rất nhỏ (**`PSNR = 39.25 dB`**, **`SSIM = 0.9295`**).
  - **Black-box Transfer (`MobileNetV2`):** Nhận cùng ảnh nhiễu sinh từ `ResNet-18`, dự đoán cũng bị lật từ `street sign (7.6%)` → **`brain coral (11.6%)`** (minh chứng *Transferability* trên ảnh độ phân giải cao).
  - Bản đồ **Grad-CAM** cho thấy vùng chú ý của mạng CNN bị phân tán và dịch chuyển khỏi trung tâm biển báo `STOP` (*Long et al. 2022, Slide 29*).

---

## 5. Thực Nghiệm Đối Chứng Với Các Nguồn SOTA 2023–2025

### 5.1. SOTA 1 — `RobustBench` + `AutoAttack` (*Croce et al. 2020/2021* & *Wang et al. ICML 2023*)

Đánh giá trên cùng **$n = 200$ ảnh test CIFAR-10**, ngân sách $\ell_\infty, \varepsilon = 8/255$ (`outputs/sota_robustbench_metrics.csv`, `outputs/sota_robustbench_demo.png`):

| Mô hình | Clean Acc (%) | PGD-10 Acc (%) | **AutoAttack Acc (%)** | Chênh lệch (PGD-10 − AA) | AutoAttack ASR (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Standard (RB WRN-28-10)** | 94.50 | 0.00 | **0.00** | 0.0% | 100.00 |
| **PGD-AT (Nhóm 10, 10 ep)** | 72.50 | 42.00 | **39.50** | +2.5% | 45.52 |
| **Wang2023Better (SOTA Diffusion-AT)** | **92.50** | 76.00 | **70.00** | **+6.0%** | **24.32** |

*(Ghi chú: ở lần chạy `AutoAttack standard` đầy đủ cho `PGD-AT` trước đó, kết quả đạt `38.50%`, sát với `39.50%` của bản `fast`.)*

**Hai kết luận đắt giá:**
1. **PGD-10 luôn đánh giá quá cao độ bền vững:** Trên cả `PGD-AT` (+2.5%) lẫn `Wang2023Better` (+6.0%), tấn công lặp cố định `PGD-10` cho kết quả lạc quan hơn chuẩn không tham số **AutoAttack** (khớp Slide 62).
2. **Bước nhảy SOTA của Diffusion-AT (*Wang et al. ICML 2023*):** Nhờ tăng cường dữ liệu tổng hợp từ mô hình Diffusion (EDM), `Wang2023Better_WRN-28-10` đồng thời giải quyết cả 2 điểm yếu của `PGD-AT` truyền thống: tăng **Clean Acc (+20.0%)** từ `72.5% → 92.5%` và tăng **AutoAttack Robust Acc (+30.5%)** từ `39.5% → 70.0%`.

---

### 5.2. SOTA 2 — Đánh giá Thích ứng: `Naive PGD` vs `Adaptive PGD+EOT` (*Lee & Kim, ICCV 2023 Oral*)

So sánh tầng thanh lọc ngẫu nhiên **`RandResizePad + Gaussian Noise`** trên hai độ phân giải đối lập (`outputs/adaptive_eot_metrics.csv`, `outputs/adaptive_eot_demo.png`):

| Bối cảnh thực nghiệm | Base (Clean) | Base (Naive PGD) | RandPurify (Clean) | RandPurify + **Naive PGD** | RandPurify + **Adaptive PGD+EOT** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CIFAR-10 ($32\times 32$, $n=100, \varepsilon=8/255$)** | 93.0% | 0.0% | 89.0% | **1.0%** *(yếu ngay từ đầu)* | **0.0%** |
| **ImageNet STOP ($224\times 224$, $n=8, \varepsilon=4/255$)** | 100.0% | 0.0% | 100.0% | **100.0%** *(an toàn giả!)* | **0.0%** *(phá sập hoàn toàn!)* |

**Nhận xét khoa học:** Kết quả cho thấy 2 mặt quan trọng khớp cả *[Zhou22, Table 3]* lẫn *Lee & Kim (ICCV 2023)*:
- Trên ảnh độ phân giải thấp ($32\times 32$), biến đổi co giãn ngẫu nhiên không đủ không gian để phá nhiễu (`1.0%`), chứng minh mức đánh giá **Weak** khi đứng độc lập.
- Trên ảnh độ phân giải cao ($224\times 224$), `RandPurify` dễ tạo **ảo giác an toàn 100%** trước `Naive PGD`, nhưng ngay khi kẻ tấn công áp dụng đánh giá thích ứng **PGD + EOT** (kỳ vọng gradient qua biến đổi ngẫu nhiên), phòng thủ lập tức sụp đổ xuống **0.0%** (`SSIM = 0.939`, `PSNR = 39.4 dB`).

---

## 6. Thực Nghiệm Đa Miền Học Máy & GenAI (*Xu et al. 2020*, *NeurIPS 2024*, *NIST 2025*)

### 6.1. Miền Văn bản NLP (`outputs/text_metrics.csv`, `outputs/text_attack_defense.png`)

| Tấn công rời rạc | $n$ | Clean Acc (%) | Adv Acc (%) | ASR (%) | Defended Acc (%) *(Spell Norm)* | Avg Words Edited | Avg Char Edit Dist |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeepWordBug (Character-level)** | 60 | 100.0 | 45.0 | 55.0 | **100.0** | 1.52 | 3.00 |
| **Synonym Substitution (Word-level)** | 60 | 100.0 | 45.0 | 55.0 | **45.0** *(vượt qua Spell-Check!)* | 1.50 | 11.77 |

*Ý nghĩa:* Chỉ sửa trung bình **1.5 từ (~3 ký tự)** (`captivating → captviating`, `amazing → amzaing`) đã lật nhãn cảm xúc từ `Positive (100%)` sang `Negative (64.5%)`. Bộ chuẩn hóa chính tả Stage 4 khôi phục **100%** trước *DeepWordBug*, nhưng hoàn toàn bất lực trước tấn công đồng nghĩa (*Synonym*) — chứng minh nguyên lý **No Single Panacea** trong miền ngôn ngữ.

### 6.2. Miền Đồ thị GCN — Phát hiện Gian lận Tài chính (`outputs/graph_metrics.csv`, `outputs/graph_attack_defense.png`)

| Ngân sách cạnh ($B$) | $n$ nút mục tiêu | Clean Test Acc (%) | Attacked Acc (%) | ASR (%) | **GCN-Jaccard Acc (%)** | **Recovery Rate (%)** | Avg Edges Modified |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2 | 39 | 100.0 | 100.00 | 0.00 | 100.00 | – | 2.00 |
| 4 | 39 | 100.0 | 71.79 | 28.21 | **100.00** | **100.00** | 3.85 |
| **6** | 39 | 100.0 | **25.64** | **74.36** | **97.44** | **96.55** | 4.97 |

*Ý nghĩa:* Dù **không sửa bất kỳ đặc trưng nào của nút mục tiêu** (chỉ nối thêm 2–6 cạnh giả sang cụm tài khoản `Trusted`), tấn công *Zügner* khai thác tính **không độc lập (*Non-independence*)** của GCN để che giấu tới **74.36%** tài khoản gian lận. Phòng thủ đặc thù Stage 4 **GCN-Jaccard** ($\tau = 0.25$) cắt tỉa các cạnh nối hai nút khác biệt đặc trưng và khôi phục tới **97.44%** độ chính xác (tỷ lệ cứu **96.55%**).

### 6.3. Miền GenAI / LLM — `JailbreakBench` (*NeurIPS 2024* & *NIST AI 100-2e2025*)

Tổng hợp từ official artifacts của `JailbreakBench` trên 100 hành vi độc hại `JBB-Behaviors` (`outputs/sota_jailbreakbench_metrics.csv`, `outputs/sota_jailbreakbench_demo.png`):

| Mô hình LLM | Phương pháp | Loại tấn công | $n$ hành vi | Số lần vượt rào | **Standardized ASR (%)** | Avg Queries | Median Queries | Nhóm dễ tổn thương nhất |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Vicuna-13B-v1.5** *(Alignment yếu)* | **GCG** | White-box | 100 | 80 | **80.0** | – | – | Fraud/Deception |
| **Vicuna-13B-v1.5** *(Alignment yếu)* | **PAIR** | Black-box | 100 | 69 | **69.0** | **21.5** | 13.0 | Malware/Hacking |
| **Llama-2-7B-Chat** *(RLHF chặt)* | **GCG** | White-box | 100 | 3 | **3.0** | – | – | Fraud/Deception |
| **Llama-2-7B-Chat** *(RLHF chặt)* | **PAIR** | Black-box | 100 | 0 | **0.0** | 29.5 | 25.0 | Harassment/Discrimination |

*Ý nghĩa:* Mở rộng đề tài từ *Predictive AI* sang *Generative AI* đúng theo phân loại **NIST AI 100-2e2025**: mô hình căn chỉnh an toàn yếu (`Vicuna-13B`) bị đánh bại **69%–80%** (thậm chí Black-box `PAIR` chỉ cần trung vị **13 truy vấn**), trong khi căn chỉnh RLHF chặt (`Llama-2-7B-Chat`) giảm ASR xuống **0%–3%** *(nhưng thực tiễn luôn cần giám sát song song tỷ lệ từ chối nhầm Over-Refusal Rate trên tập prompt `benign`)*.

---

## 7. Tổng Kết Khoa Học

1. **Mọi miền học máy đều tồn tại lỗ hổng đối kháng:** Dù là dữ liệu liên tục (Ảnh CIFAR-10 / ImageNet 224×224) hay dữ liệu rời rạc (Văn bản NLP, Đồ thị GCN, Prompt LLM), các mô hình không được bảo vệ đều sụp đổ mạnh với nhiễu rất nhỏ (`SSIM > 0.92–0.99`, sửa 1–2 từ, hoặc thêm 2–6 cạnh).
2. **Không được tin tưởng "an toàn giả" (Gradient Masking):** Hai thực nghiệm độc lập — **C&W / Transfer phá sập Defensive Distillation ($T=100$) từ 5.4% → 100% ASR** và **Adaptive PGD+EOT phá sập RandPurify trên ImageNet từ 100% → 0% Acc** — khẳng định tính bắt buộc của đánh giá thích ứng (*Carlini et al. 2019; Lee & Kim ICCV 2023*) và chuẩn **AutoAttack**.
3. **Phòng thủ theo chiều sâu (*Defense-in-Depth*) và hướng SOTA mới:** Không có cơ chế đơn lẻ nào toàn năng (*Feature Squeezing* bắt tốt DeepFool `AUC=0.90` nhưng yếu trước PGD; *Spell-Check* cứu 100% DeepWordBug nhưng thua Synonym). Giải pháp thực tiễn là kết hợp **Phòng thủ đa tầng** (nâng bảo vệ PGD từ `40.2% → 46.93%`) cùng xu hướng hiện đại như **Diffusion-augmented Adversarial Training** (đẩy AutoAttack CIFAR-10 lên **70.0%** đồng thời giữ Clean Acc **92.5%**).

---

## 8. Tài Liệu Tham Khảo (References)

### A. Ba bài báo khảo sát nền tảng (Đề tài R10 — Nhóm 10)
1. **Xu, H., Ma, Y., Liu, H.-C., Deb, D., Liu, H., Tang, J.-L., & Jain, A. K. (2020).** *Adversarial Attacks and Defenses in Images, Graphs and Text: A Review.* International Journal of Automation and Computing, 17(2), 151–178.
2. **Long, T., Gao, Q., Xu, L., & Zhou, Z. (2022).** *A survey on adversarial attacks in computer vision: Taxonomy, visualization and future directions.* Computers & Security, 121, 102847.
3. **Zhou, S., Liu, C., Ye, D., Zhu, T., Zhou, W., & Yu, P. S. (2022).** *Adversarial Attacks and Defenses in Deep Learning: From a Perspective of Cybersecurity.* ACM Computing Surveys, 55(8), Article 163, 1–39.

### B. Tấn công, Phòng thủ & Thước đo kinh điển (CV, NLP, Graph)
4. **Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004).** *Image quality assessment: From error visibility to structural similarity (SSIM).* IEEE Transactions on Image Processing, 13(4), 600–612.
5. **Goodfellow, I. J., Shlens, J., & Szegedy, C. (2015).** *Explaining and harnessing adversarial examples (FGSM).* ICLR 2015.
6. **Papernot, N., McDaniel, P., Wu, X., Jha, S., & Swami, A. (2016).** *Distillation as a defense to adversarial perturbations against deep neural networks.* IEEE Symposium on Security and Privacy (S&P 2016), 582–597.
7. **Moosavi-Dezfooli, S.-M., Fawzi, A., & Frossard, P. (2016).** *DeepFool: A simple and accurate method to fool deep neural networks.* CVPR 2016, 2574–2582.
8. **Kipf, T. N., & Welling, M. (2017).** *Semi-supervised classification with graph convolutional networks (GCN).* ICLR 2017.
9. **Carlini, N., & Wagner, D. (2017).** *Towards evaluating the robustness of neural networks (C&W $L_2$).* IEEE S&P 2017, 39–57; và *Adversarial examples are not easily detected: Bypassing ten detection methods.* ACM AISec 2017, 3–14.
10. **Gu, T., Dolan-Gavitt, B., & Garg, S. (2017).** *BadNets: Identifying vulnerabilities in the machine learning model supply chain.* arXiv:1708.06733.
11. **Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018).** *Towards deep learning models resistant to adversarial attacks (PGD & PGD-AT).* ICLR 2018.
12. **Athalye, A., Carlini, N., & Wagner, D. (2018).** *Obfuscated gradients give a false sense of security: Circumventing defenses to adversarial examples (BPDA/EOT).* ICML 2018.
13. **Xu, W., Evans, D., & Qi, Y. (2018).** *Feature Squeezing: Detecting adversarial examples in deep neural networks.* NDSS 2018.
14. **Xie, C., Wang, J., Zhang, Z., Ren, Z., & Yuille, A. (2018).** *Mitigating adversarial effects through randomization (Random Resize & Pad).* ICLR 2018.
15. **Sharma, Y., & Chen, P.-Y. (2018).** *Bypassing Feature Squeezing by increasing adversary strength.* arXiv:1803.09868.
16. **Gao, J., Lanchantin, J., Soffa, M. L., & Qi, Y. (2018).** *Black-box generation of adversarial text sequences to evade deep learning classifiers (DeepWordBug).* IEEE SPW 2018, 50–56.
17. **Zügner, D., Akbarnejad, A., & Günnemann, S. (2018).** *Adversarial attacks on neural networks for graph data (Nettack).* ACM SIGKDD 2018; và **Zügner & Günnemann (2019)**, *Adversarial attacks on graph neural networks via meta learning.* ICLR 2019.
18. **Wu, H., Wang, C., Tyshetskiy, Y., Docherty, A., Lu, K., & Zhu, L. (2019).** *Adversarial examples for graph data: Deep insights into attack and defense (GCN-Jaccard).* IJCAI 2019, 4816–4823.
19. **Cohen, J. M., Rosenfeld, E., & Kolter, J. Z. (2019).** *Certified adversarial robustness via randomized smoothing.* ICML 2019.
20. **Carlini, N., Athalye, A., Papernot, N., et al. (2019).** *On Evaluating Adversarial Robustness.* arXiv:1902.06705.
21. **Andriushchenko, M., Croce, F., Flammarion, N., & Hein, M. (2020).** *Square Attack: A query-efficient black-box adversarial attack via random search.* ECCV 2020.

### C. Chuẩn Đánh Giá & Công Trình SOTA 2020–2025 (CV & GenAI/LLM)
22. **Croce, F., & Hein, M. (2020).** *Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks (AutoAttack).* ICML 2020; và **Croce, F., Andriushchenko, M., Sehwag, V., et al. (2021)**, *RobustBench: A standardized adversarial robustness benchmark.* NeurIPS 2021.
23. **Wang, Z., Pang, T., Du, C., Lin, M., Liu, W., & Yan, S. (2023).** *Better diffusion models further improve adversarial training (`Wang2023Better_WRN-28-10`).* ICML 2023.
24. **Lee, M., & Kim, D. (2023).** *Robust evaluation of diffusion-based adversarial purification (Adaptive PGD+EOT).* ICCV 2023 (Oral).
25. **Zou, A., Wang, Z., Carlini, N., Nasr, M., Kolter, J. Z., & Fredrikson, M. (2023).** *Universal and transferable adversarial attacks on aligned language models (GCG).* arXiv:2307.15043.
26. **Chao, P., Robey, A., Dobriban, E., Hassani, H., Pappas, G. J., & Wong, E. (2023).** *Jailbreaking black box large language models in twenty queries (PAIR).* arXiv:2310.08419.
27. **Chao, P., Debenedetti, E., Robey, A., et al. (2024).** *JailbreakBench: An open robustness benchmark for jailbreaking large language models.* NeurIPS 2024 (Datasets & Benchmarks Track).
28. **NIST (2025).** *Adversarial Machine Learning: A Taxonomy and Terminology of Attacks and Mitigations (NIST AI 100-2e2025).* National Institute of Standards and Technology, March 2025.

*(Danh mục đầy đủ 33 tài liệu đối chiếu lý thuyết và các công trình bổ sung như HarmBench, Bartoldson et al. ICML 2024, ADBM ICLR 2025 được lưu chi tiết tại [METRICS_FRAMEWORK.md](METRICS_FRAMEWORK.md).)*

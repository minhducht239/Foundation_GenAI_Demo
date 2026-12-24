# Khung Lý Thuyết & Hệ Thống Metric Đánh Giá Tấn Công và Phòng Thủ Đối Kháng

> **Tài liệu nền tảng cho đề tài:** *Tấn công và Phòng thủ Đối kháng trong các lĩnh vực Học máy* (Nhóm 10)  
> **Ba bài báo khảo sát cốt lõi (R10):**  
> - **[Xu20]** H. Xu et al. (2020), *Adversarial Attacks and Defenses in Images, Graphs and Text: A Review*, Int. J. Autom. Comput. 17(2), 151–178.  
> - **[Long22]** T. Long et al. (2022), *A survey on adversarial attacks in computer vision: Taxonomy, visualization and future directions*, Computers & Security 121, 102847.  
> - **[Zhou22]** S. Zhou et al. (2022), *Adversarial Attacks and Defenses in Deep Learning: From a Perspective of Cybersecurity*, ACM Computing Surveys 55(8), Article 163.

---

## 1. Ký Hiệu Toán Học & Khái Niệm Nền Tảng

Thống nhất ký hiệu theo **[Xu20, Table 1]** và *Báo cáo Nhóm 10 (Slide 8–10)*:

| Ký hiệu | Ý nghĩa |
| :--- | :--- |
| $(x, y) \sim \mathcal{D}$ | Mẫu dữ liệu sạch $x$ và nhãn thật $y \in \mathcal{Y} = \{1, \dots, K\}$ lấy từ phân phối tự nhiên $\mathcal{D}$. |
| $Z(x) \in \mathbb{R}^K$ | Vector **logits** (đầu ra trước lớp Softmax). |
| $F(x) = \text{softmax}(Z(x)) \in [0, 1]^K$ | Vector xác suất dự đoán của mô hình với tham số $\theta$. |
| $C(x) = \arg\max_k F(x)_k$ | Nhãn phân loại dự đoán của mô hình. |
| $\delta, \; x' = x + \delta$ | Nhiễu đối kháng $\delta$ và mẫu đối kháng $x'$ (với ảnh hợp lệ $x' \in [0, 1]^d$). |
| $B_\varepsilon^{(p)}(x) = \{x' : \|x' - x\|_p \le \varepsilon\}$ | Hình cầu bán kính $\varepsilon$ quanh $x$ theo chuẩn $\ell_p$ (ngân sách nhiễu). |
| $t \in \mathcal{Y}, \; t \neq y$ | Nhãn đích trong tấn công có mục tiêu (*Targeted Attack*). |
| $D(x) \in \{0, 1\}$ | Bộ phát hiện mẫu đối kháng (*Detector*): $0$ = sạch, $1$ = đối kháng. |

### Hai định nghĩa gốc về An toàn Mô hình (*[Xu20, Sec 2.2]*)

1. **Độ bền vững (*Robustness* — theo khoảng cách nhiễu tối thiểu):**
   - Nhiễu tối thiểu làm mô hình đoán sai (*Definition 1*):
     $$\delta_{\min}(x; F) = \arg\min_{\delta} \|\delta\|_p \quad \text{s.t.} \quad C(x + \delta) \neq y$$
   - Độ bền vững cục bộ (*Definition 2*): $r(x, F) = \|\delta_{\min}\|_p$; độ bền vững toàn cục (*Definition 3*):
     $$\rho(F) = \mathbb{E}_{x \sim \mathcal{D}} \big[ r(x, F) \big]$$
   - *Ý nghĩa:* $\rho(F)$ càng lớn thì biên quyết định càng xa dữ liệu sạch, kẻ tấn công buộc phải đánh đổi nhiều độ méo hơn để đánh lừa mô hình.

2. **Rủi ro đối kháng (*Adversarial Risk* — theo hàm mất mát xấu nhất trong $B_\varepsilon(x)$):**
   - Khác với rủi ro thực nghiệm thông thường $\mathcal{R}(F) = \mathbb{E}_{(x,y)\sim\mathcal{D}}[\mathcal{L}(\theta, x, y)]$, rủi ro đối kháng (*Definitions 4–6*) đo tổn thất tại điểm **xấu nhất** trong lân cận bán kính $\varepsilon$:
     $$\mathcal{R}_{\text{adv}}(F) = \mathbb{E}_{(x, y) \sim \mathcal{D}} \left[ \max_{x' \in B_\varepsilon^{(p)}(x)} \mathcal{L}(\theta, x', y) \right]$$
   - *Ý nghĩa:* $\mathcal{R}_{\text{adv}}(F)$ là cơ sở hình thức của bài toán tối ưu **Min-Max** trong *PGD Adversarial Training* (*Madry et al., ICLR 2018*).

---

## 2. Khung Metric Đánh Giá TẤN CÔNG (Khi nào Tấn công Thành công?)

Theo **[Xu20, Sec 2.2]**, **[Long22, Sec 3.2]** và **[Zhou22, Sec 3.6 & 6]**, một cuộc tấn công đối kháng chỉ được kết luận là **thành công** khi thỏa mãn **đồng thời 2 điều kiện**:

$$\text{Tấn công thành công} \iff \underbrace{\text{Hiệu quả đánh lừa (Effectiveness)}}_{\text{Làm sai quyết định mô hình}} \;\land\; \underbrace{\text{Tính khó nhận biết / Bảo toàn ngữ nghĩa (Imperceptibility)}}_{\text{Không phá hỏng bản chất dữ liệu với con người}}$$

> [!IMPORTANT]
> Nếu tăng nhiễu vượt quá ràng buộc khiến ảnh biến dạng thành nhiễu trắng, câu văn mất nghĩa hoặc đồ thị bị phá vỡ cấu trúc, mô hình đoán sai nhưng **không được tính là tấn công đối kháng hợp lệ** (*[Zhou22, Sec 3.6]*).

### 2.1. Nhóm Metric Hiệu quả (Effectiveness) & Mốc Thực nghiệm Kinh điển

Gọi $N$ là tổng số mẫu kiểm thử và tập mẫu mô hình vốn phân loại đúng trên dữ liệu sạch là:
$$\mathcal{S}_{\text{ok}} = \{ i \in \{1,\dots,N\} : C(x_i) = y_i \}$$

| Metric | Công thức toán học | Mốc tham khảo từ các công trình gốc (kèm nguồn) |
| :--- | :--- | :--- |
| **Clean Accuracy** | $\text{Acc}_{\text{clean}} = \frac{1}{N} \sum_{i=1}^N \mathbb{I}[C(x_i) = y_i]$ | Mốc chuẩn trước khi tấn công (VD: CIFAR-10 ResNet-18 của repo đạt **89.4%** trong [REPORT.md](file:///d:/Foundation_GenAI_Demo/REPORT.md)). |
| **Adversarial Accuracy** | $\text{Acc}_{\text{adv}} = \frac{1}{N} \sum_{i=1}^N \mathbb{I}[C(x'_i) = y_i]$ | Trên ImageNet không phòng thủ, **DeepFool** & **C&W** hạ Top-1 Acc xuống **0%** trên Inception & ResNet; **FGSM** hạ xuống **33.2%** (Inception) và **26.3%** (ResNet) (*Xie et al. 2018*, trích tại **[Zhou22, Table 4]**). |
| **Untargeted ASR** | $\text{ASR}_{\text{un}} = \frac{\sum_{i \in \mathcal{S}_{\text{ok}}} \mathbb{I}[C(x'_i) \neq y_i]}{|\mathcal{S}_{\text{ok}}|}$ | - **FGSM trên MNIST:** **89.4%** misclassification (*Goodfellow et al. 2015*, trích tại **[Long22, Sec 4.1]**).<br>- **DeepFool trên MNIST (LeNet):** **> 90%** mẫu bị lừa với $\ell_\infty < 0.1$ (*Moosavi-Dezfooli et al. 2016*, trích tại **[Xu20, Sec 3.1.4]**).<br>- **BIM / MI-FGSM / PGD trên MNIST & CIFAR-10 ($L_2 \approx 3$):** **ASR ≈ 100%** (*Wu et al. 2021*, trích tại **[Zhou22, Sec 6.1]**).<br>- **PGD trên CIFAR-100:** **ASR > 99%** (*Buckman et al. 2018; Song et al. 2019*, trích tại **[Zhou22, Sec 6.2]**).<br>- **PGD trên ImageNet (VGG, $\varepsilon_\infty < 0.01$):** **ASR = 100%** (*Liu et al. 2019*, trích tại **[Zhou22, Sec 6.4]**). |
| **Targeted ASR** | $\text{ASR}_{\text{tar}} = \frac{\sum_{i: y_i \neq t} \mathbb{I}[C(x'_i) = t]}{|\{i : y_i \neq t\}|}$ | Tấn công vật lý có mục tiêu **RP2** (biển `STOP` $\to$ `Speed Limit 45`): **100%** ASR với poster/miếng dán ngụy trang và **66.67%** với graffiti qua 15 cấu hình góc/khoảng cách (*Eykholt et al. CVPR 2018*, trích tại **[Xu20, Sec 3.2.2]** & *Slide 6*). |
| **Fooling Rate (UAP)** | $\text{FR}(v) = \frac{1}{N} \sum_{i=1}^N \mathbb{I}[C(x_i + v) \neq C(x_i)]$ | **UAP** trên ILSVRC 2012 (ResNet-152) đạt **85.4%** tỷ lệ đánh lừa toàn tập test chỉ với 1 vector nhiễu duy nhất (*Moosavi-Dezfooli et al. CVPR 2017*, trích tại **[Xu20, Sec 3.1.10]**). |
| **Transferability Rate** | $\text{TR}(F_s \to F_t) = \text{ASR}_{F_t}\big(x'_{\text{crafted on } F_s}\big)$ | - **SI-NI-TI-DIM:** trung bình **93.1%** ASR trong thiết lập Black-box (*Lin et al. ICLR 2020*, trích tại **[Long22, Sec 4.4]**).<br>- **VMI-FGSM:** trung bình **90.1%** ASR trước 9 mô hình phòng thủ (*Wang & He CVPR 2021*, trích tại **[Long22, Sec 4.1]**).<br>- **Ensemble Transfer:** có thể đạt tới **100%** trong một số thiết lập (*Lu et al. 2017*, trích tại **[Long22, Sec 4.2]**). |
| **Query Efficiency** | $\overline{Q} = \frac{1}{N} \sum_{i=1}^N Q_i$ | Số truy vấn Black-box đã giảm từ **hàng triệu** (thế hệ ZOO đầu tiên) xuống **dưới 1.000 truy vấn** với các phương pháp hiện đại (*SurFree — Maho et al. CVPR 2021*, trích tại **[Zhou22, Sec 3.4.3]**; *Square Attack — Andriushchenko et al. ECCV 2020*). |
| **Backdoor Stealthiness & ASR** | $\Delta_{\text{clean}} = \text{Acc}_{\text{clean}}(F_{\text{std}}) - \text{Acc}_{\text{clean}}(F_{\text{bd}})$ và $\text{ASR}_{\text{trig}}$ | **BadNets** (*Gu et al. 2017*, khung nền tảng của *[Zhou22, Sec 2.3.2]*): trên MNIST giữ **Clean Acc ≈ 99%** (hầu như không đổi so với bản sạch) nhưng khi gắn trigger đạt **Targeted ASR > 99%**; các chuẩn đánh giá lại trên CIFAR-10 đạt **Clean Acc 85–93%** với **ASR 90–99%**. |

### 2.2. Nhóm Metric Khó Nhận Biết & Ràng Buộc Theo Từng Miền (Stage 5 APT)

#### A. Miền Hình ảnh (Computer Vision)
1. **Chuẩn khoảng cách $\ell_p$ & Ngân sách chuẩn hóa (Benchmark Budgets):**
   - **$\ell_0$** ($\|\delta\|_0 = \#\{j : |\delta_j| > 0\}$): Ví dụ **One-Pixel Attack** (*Su et al. IEEE TEVC 2019*, trích tại **[Xu20, Sec 3.1.9]**) chỉ sửa **1 pixel duy nhất ($\ell_0 = 1$)** vẫn đánh lừa được **63.5%** mẫu test CIFAR-10 trên VGG16 (Clean Acc 85.5%).
   - **$\ell_2$** ($\|\delta\|_2 = \sqrt{\sum_j \delta_j^2}$): Dùng cho tối ưu nhiễu nhỏ nhất (*DeepFool*, *C&W $L_2$*); chuẩn đánh giá CIFAR-10 của **RobustBench** là **$\varepsilon_2 = 0.5$** (*Croce et al. NeurIPS 2021*, Slide 10).
   - **$\ell_\infty$** ($\|\delta\|_\infty = \max_j |\delta_j|$): Các mức ngân sách chuẩn hóa rộng rãi nhất trong văn học khoa học:
     - **MNIST:** **$\varepsilon_\infty = 0.3$** (*Madry et al. ICLR 2018*, trích tại **[Xu20, Ref 14]**, **[Zhou22, Ref 3]** & Slide 10).
     - **CIFAR-10:** **$\varepsilon_\infty = 8/255 \approx 0.03137$** (*Madry et al. ICLR 2018*; *Croce et al. 2021 — RobustBench*, Slide 10).
     - **SVHN:** **$\varepsilon_\infty = 0.047 \approx 12/255$** (*Buckman et al. ICLR 2018*, trích tại **[Zhou22, Sec 6.3]**).
     - **ImageNet:** **$\varepsilon_\infty = 4/255 \approx 0.01569$** (*Croce et al. 2021 — RobustBench*, Slide 10).
2. **Chỉ số cảm nhận thị giác (*Revisit Imperceptibility* — [Zhou22, Sec 3.6]):**
   - **[Zhou22, Sec 3.6]** và *Xu et al. (ICLR 2019 — StrAttack)* chỉ rõ chuẩn $\ell_p$ không phải điều kiện cần và đủ để phản ánh thị giác con người (một ảnh xoay/dịch nhỏ có $\ell_2$ lớn nhưng mắt người không thấy biến dạng). Do đó cần báo cáo kèm các thước đo chất lượng ảnh chuẩn (IQA):
     - **PSNR (Peak Signal-to-Noise Ratio):**
       $$\text{PSNR}(x, x') = 10 \log_{10}\left(\frac{\text{MAX}^2}{\text{MSE}(x, x')}\right) \quad (\text{dB}, \; \text{MAX}=1)$$
       Trong chuẩn kỹ thuật chất lượng ảnh 8-bit, **PSNR $\ge 30\text{ dB}$** là ngưỡng cơ sở cho chất lượng tái tạo tốt/khó nhận biết biến dạng, nhưng cần ghép với SSIM vì PSNR chỉ đo sai số từng pixel (*Wang et al., IEEE TIP 2004*).
     - **SSIM (Structural Similarity Index — *Wang, Bovik, Sheikh & Simoncelli, IEEE TIP 2004*):**
       $$\text{SSIM}(x, x') = \frac{(2\mu_x\mu_{x'} + c_1)(2\sigma_{xx'} + c_2)}{(\mu_x^2 + \mu_{x'}^2 + c_1)(\sigma_x^2 + \sigma_{x'}^2 + c_2)} \in [-1, 1]$$
       Đo độ tương đồng độ sáng, tương phản và cấu trúc tương quan chặt với thị giác con người (*Mean Opinion Score*); giá trị tiến sát **$1.0$** (thường **$> 0.90$–$0.95$** trong bài toán độ trung thực cao) cho thấy cấu trúc ảnh được bảo toàn sát bản gốc.
3. **Dịch chuyển bản đồ chú ý (*Attention Shift* — *Chen et al. IEEE TPAMI 2022*, trích tại [Long22, Sec 4.3]):**
   - Đo sự dịch chuyển bản đồ nhiệt Grad-CAM / Attention $\Delta\text{CAM} = \|\text{CAM}(x') - \text{CAM}(x)\|_1$ để kiểm chứng tấn công đã đánh lạc hướng đặc trưng ngữ nghĩa chung giữa các kiến trúc mạng.

#### B. Miền Văn bản (NLP — *[Xu20, Sec 7]*)
Do dữ liệu văn bản rời rạc, tính khó nhận biết được đo qua khoảng cách chỉnh sửa và bảo toàn ngữ nghĩa:
- **Character Edit Distance (Levenshtein):** Số thao tác thêm/xóa/thay/hoán đổi ký tự nhỏ nhất.
  - **HotFlip** (*Ebrahimi et al. ACL 2018*, trích tại **[Xu20, Fig. 11]**): chỉ đổi **1 ký tự duy nhất** (`mood` $\to$ `mooP`) đã lật nhãn chủ đề từ `57% World` sang `95% Sci/Tech`.
  - **DeepWordBug** (*Gao et al. IEEE SPW 2018*, trích tại **[Xu20, Sec 7.2.2]**): tối thiểu hóa khoảng cách Levenshtein ở các từ có điểm saliency cao, làm giảm độ chính xác trung bình **~68%** trên Word-LSTM (VD: IMDB từ **~87% $\to$ ~26%**, Enron Spam từ **~99% $\to$ ~40%**) và **~48%** trên Char-CNN.
- **Tấn công mức câu bảo toàn ngữ nghĩa — AddSent** (*Jia & Liang EMNLP 2017*, trích tại **[Xu20, Sec 7.3.1]**): chèn 1 câu không mâu thuẫn ngữ nghĩa vào đoạn văn SQuAD làm tụt điểm trung bình của 16 mô hình Đọc hiểu SOTA từ **75% F1 xuống 36% F1**.

#### C. Miền Đồ thị (GNN/GCN — *[Xu20, Sec 6]*)
- **Ngân sách cạnh (*Edge Perturbation Budget $B$*):** Số cạnh thêm/xóa hoặc tỷ lệ phần trăm cạnh bị sửa.
  - **Meta-learning Graph Poisoning** (*Zügner & Günnemann ICLR 2019*, trích tại **[Xu20, Sec 6.4]**): chỉ nhiễu loạn **5% số cạnh** của đồ thị trích dẫn CiteSeer đã đẩy tỷ lệ phân loại sai của GCN lên **> 30%**.
- **Ràng buộc bất biến cấu trúc (*Unnoticeability Constraints*):**
  - *Zügner et al. (KDD 2018 — Nettack)*, trích tại **[Xu20, Sec 6.2]**: yêu cầu bảo toàn **phân phối bậc nút** (*degree distribution*) và **tính đồng xuất hiện đặc trưng** (*feature co-occurrence*).
  - *Ma et al. (2019 — ReWatt)*, trích tại **[Xu20, Sec 6.6]**: dùng phép nối lại cạnh (*rewiring* trong phạm vi 2-hop) để giữ gần như nguyên vẹn **trị riêng của ma trận Laplacian đồ thị**, tránh bị phát hiện.

---

## 3. Khung Metric Đánh Giá PHÒNG THỦ (Khi nào Phòng thủ Thành công?)

Theo **[Xu20, Sec 4]**, **[Zhou22, Sec 4 & Table 3]** và *Carlini et al. (2019)*, một phòng thủ **chỉ được coi là thành công thực sự** khi vượt qua **4 tầng thẩm định**:

### 3.1. Cân bằng Độ chính xác – Độ bền vững (*Accuracy–Robustness Trade-off* — Slide 62)

- *Tsipras et al. (ICLR 2019)* (trích tại **[Xu20, Ref 25]** & **[Zhou22, Sec 3.2]**) chứng minh sự căng thẳng nội tại giữa độ chính xác trên dữ liệu sạch và độ bền vững đối kháng. Do đó, đánh giá phòng thủ **luôn phải đặt song song 2 chỉ số**:
  - **Mốc chuẩn PGD-AT (*Madry et al., ICLR 2018*):**
    - Trên **MNIST ($\varepsilon_\infty = 0.3$):** giữ độ chính xác bền vững **> 90%** trước tấn công PGD.
    - Trên **CIFAR-10 ($\varepsilon_\infty = 8/255$):** đạt độ chính xác bền vững khoảng **44%–47%** trước tấn công white-box PGD mạnh (đánh đổi giảm một phần Clean Acc so với mô hình chuẩn).
  - **Mốc chuẩn trên CIFAR-100:** dưới PGD-AT chuẩn (*Madry et al.*), PGD 10 bước vẫn đạt **ASR = 77.28%** trên ResNet (*Kumari et al. IJCAI 2019*, trích tại **[Zhou22, Sec 6.2]**) — cho thấy bài toán 100 lớp khó phòng thủ hơn nhiều so với 10 lớp.
  - **Mốc chuẩn trên SVHN ($\varepsilon_\infty \le 0.047$):** PGD hạ độ chính xác xuống **6.99%**, nhưng kết hợp *Adversarial Training + Discretization (Thermometer Encoding)* nâng lại lên **94.77%** (*Buckman et al. ICLR 2018*, trích tại **[Zhou22, Sec 6.3]**).
- **Tăng khoảng cách nhiễu tối thiểu $r(x, F)$:** Một phòng thủ hiệu quả đẩy biên quyết định ra xa mẫu sạch, buộc các tấn công không giới hạn $\varepsilon$ (DeepFool, C&W $L_2$) phải tăng chuẩn $L_2 / L_\infty$ lên nhiều lần (VD trong [REPORT.md](file:///d:/Foundation_GenAI_Demo/REPORT.md): trên `PGD-AT`, DeepFool phải tăng Mean $L_2$ gấp **5.6 lần**, từ `0.1842` $\to$ `1.0321`).

### 3.2. Bộ Kiểm Tra "Chống An Toàn Giả" — Phát Hiện Gradient Masking (*Slide 38*)

Theo **checklist chuẩn hóa** của *Carlini, Athalye, Papernot et al. (2019, "On Evaluating Adversarial Robustness")* và *Athalye et al. (ICML 2018)* (trích tại **[Xu20, Sec 4.1.5]**), phòng thủ **THẤT BẠI** nếu vi phạm bất kỳ quy tắc nào sau đây:

| # | Sanity Check (*Carlini et al., 2019; Athalye et al., 2018*) | Dấu hiệu Phòng thủ THẬT | Dấu hiệu Gradient Masking (THẤT BẠI) |
| :-: | :--- | :--- | :--- |
| 1 | **Iterative vs One-step** | Tấn công lặp (`PGD`, `BIM`) luôn mạnh hơn (Acc thấp hơn) tấn công 1 bước (`FGSM`). | `FGSM` mạnh hơn `PGD`, hoặc cả hai thất bại do gradient bị triệt tiêu/nhiễu loạn. |
| 2 | **White-box vs Black-box** | Tấn công White-box luôn mạnh hơn Black-box Transfer (vì White-box biết toàn bộ thông tin). | Transfer Attack từ mô hình khác lại phá mạnh hơn White-box trực tiếp (*Papernot et al. 2017*). |
| 3 | **Tăng $\varepsilon$ không giới hạn** | Khi tăng ngân sách $\varepsilon$ đủ lớn, $\text{Acc}_{\text{adv}}$ phải giảm đều về $0\%$. | $\varepsilon$ rất lớn nhưng tấn công gradient vẫn không hạ được độ chính xác. |
| 4 | **Tối ưu trên Logits (C&W) vs Softmax** | Độ bền vững giữ ổn định khi đổi hàm mất mát sang margin trên logits $Z$. | `FGSM` trên Softmax bị vô hiệu nhưng **C&W (logits)** phá sập hoàn toàn — minh chứng kinh điển với *Defensive Distillation* (*Carlini & Wagner, IEEE S&P 2017*, trích tại **[Xu20, Sec 4.1.1 & 4.1.5]**). |
| 5 | **Tấn công không cần Gradient** | Đứng vững tương đương trước tấn công bậc 0 (*Square Attack*, *One-Pixel*). | Chống được tấn công gradient nhưng gục trước tìm kiếm không đạo hàm (*[Long22, Sec 4.3]*). |

### 3.3. Metric Chuyên Biệt Theo 5 Giai Đoạn Phòng Thủ APT (*[Zhou22, Sec 4 & Table 3]*)

**[Zhou22, Sec 4.6 & Table 3]** phân loại mức độ sức mạnh phòng thủ thành 3 cấp chuẩn:
- **Strong:** Chống chịu được các tấn công mạnh SOTA như **PGD** hoặc **C&W** trên đa số tập dữ liệu (nhóm Stage 1 Certification và Stage 2 PGD-AT).
- **Moderate:** Chống được phần lớn tấn công cơ bản nhưng kém hiệu quả trước tấn công mạnh/lặp (nhóm FGSM-AT, SAP, Variance Layers).
- **Weak:** Chỉ phát hiện hoặc giảm nhẹ đơn lẻ mà không đảm bảo phân loại đúng trước tấn công thích ứng (nhóm Detection, Randomization đứng độc lập).

#### Stage 1 — Phòng thủ có Chứng minh (*Robustness Certification*)
- **Randomized Smoothing (*Cohen, Rosenfeld & Kolter, ICML 2019*):** Với bộ phân loại làm mịn $g(x) = \arg\max_c \mathbb{P}_{\eta \sim \mathcal{N}(0, \sigma^2 I)}(f(x+\eta)=c)$, nếu cận dưới xác suất lớp trội là $\underline{p}_A$ và cận trên lớp đứng thứ hai là $\overline{p}_B$, mô hình được **chứng minh toán học chặt (tight)** an toàn trước mọi nhiễu $\|\delta\|_2 < R$:
  $$R(x) = \frac{\sigma}{2}\left(\Phi^{-1}(\underline{p}_A) - \Phi^{-1}(\overline{p}_B)\right) \;\ge\; \sigma \, \Phi^{-1}(\underline{p}_A) \quad (\text{khi đặt } \overline{p}_B = 1 - \underline{p}_A \text{ và } \underline{p}_A > 0.5)$$
- **Metrics đánh giá:** **Certified Accuracy tại bán kính $r_0$** ($\frac{1}{N}\sum \mathbb{I}[g(x_i)=y_i \land R(x_i) \ge r_0]$), **Mean Certified Radius $\bar{R}$**, và **Abstain Rate** (tỷ lệ mẫu có $\underline{p}_A \le 0.5$ phải từ chối dự đoán).

#### Stage 3 & 4 — Thanh lọc Đầu vào & Phòng thủ Đặc thù Miền (*Purification & Domain-Specific*)
- **Randomization trên ImageNet (*Xie et al., ICLR 2018*, trích tại [Zhou22, Sec 6.4 & Table 4]):**
  - Chỉ thêm tầng *Random Resize & Pad* nâng Top-1 Acc của Inception lên: `FGSM` (**33.2% $\to$ 65.1%**, tăng **+31.9%**), `DeepFool` (**0% $\to$ 98.3%**), `C&W` (**0% $\to$ 96.9%**).
  - *Lưu ý giới hạn:* Hiệu quả rất cao trước tấn công lặp không thích ứng (do overfitting của mẫu nhiễu), nhưng có thể bị vượt qua bởi tấn công thích ứng *EOT* (*Athalye et al., ICML 2018* — Slide 38).
- **GCN-Jaccard trên Đồ thị (*Wu et al., IJCAI 2019*, trích tại [Zhou22, Sec 4.5.2]):**
  - Đo bằng **Recovery Rate** (tỷ lệ nút bị tấn công được khôi phục nhãn đúng sau khi cắt cạnh có độ tương đồng Jaccard $J(x_u, x_v) < \tau$) và **Clean Accuracy Preservation** (do cạnh tự nhiên có tính homophily cao nên cắt cạnh Jaccard thấp hầu như không làm giảm độ chính xác trên đồ thị sạch).
- **Chuẩn hóa chính tả trên Văn bản (*NLP Stage 4*):**
  - Đo bằng **Recovery Rate** trước tấn công mức ký tự (*DeepWordBug*), đồng thời đối chứng với tấn công mức từ đồng nghĩa (*Synonym*) để nhận diện giới hạn phạm vi bảo vệ.

#### Stage 5 — Phát hiện Mẫu Đối kháng (*Adversarial Example Detection*)
Theo **5 khuyến nghị đánh giá Detector** của *Carlini & Wagner (AISec 2017)* (trích trực tiếp tại **[Xu20, Sec 4.3.4]**):
1. Đánh giá trên nhiều tập dữ liệu ngoài MNIST.
2. **Bắt buộc báo cáo đồng thời cả False Positive Rate (FPR) và True Positive Rate (TPR)** (không được chỉ báo cáo TPR!).
3. Đánh giá dưới tấn công mạnh & 3 cấp độ hiểu biết (*Zero-knowledge*, *Limited-knowledge*, *Perfect-knowledge* — Slide 49).

| Metric | Công thức | Chuẩn cấu hình từ tài liệu gốc |
| :--- | :--- | :--- |
| **FPR (False Positive Rate)** | $\frac{\text{FP}}{\text{FP} + \text{TN}}$ | **Chuẩn hiệu chuẩn của Feature Squeezing (*Xu, Evans & Qi, NDSS 2018*):** chọn ngưỡng phát hiện $\tau$ thuần trên tập validation sạch sao cho **$\text{FPR} \le 5\%$** (tối đa 5% ảnh sạch bị gắn cờ nhầm). |
| **TPR (Recall) @ FPR ≤ 5%** | $\frac{\text{TP}}{\text{TP} + \text{FN}}$ | Tỷ lệ bắt trúng mẫu đối kháng tại ngưỡng đã khóa FPR ≤ 5%. |
| **Precision & F1-score** | $\text{Prec} = \frac{\text{TP}}{\text{TP}+\text{FP}}, \; F_1 = \frac{2\cdot\text{Prec}\cdot\text{TPR}}{\text{Prec}+\text{TPR}}$ | Phản ánh chất lượng cảnh báo khi cân bằng giữa phát hiện đúng và báo động giả. |
| **ROC-AUC** | $\int_0^1 \text{TPR}(\text{FPR})\, d(\text{FPR})$ | Thước đo phân tách độc lập ngưỡng $\tau$: `1.0` = phân tách hoàn hảo; `0.5` = đoán ngẫu nhiên. |

> [!WARNING]
> **Đối chiếu bài học thực nghiệm trong [REPORT.md](file:///d:/Foundation_GenAI_Demo/REPORT.md):** Ở bản ban đầu của repo, Feature Squeezing dùng `avg_pool2d(3×3)` trên ảnh CIFAR-10 $32\times 32$ ở ngưỡng chưa hiệu chuẩn `0.35`, khiến `FPR = 71.2%` và `ROC-AUC = 0.5986` (vi phạm nghiêm trọng chuẩn `FPR ≤ 5%` của *Xu et al., NDSS 2018*). Bản nâng cấp trong [src/defenses.py](file:///d:/Foundation_GenAI_Demo/src/defenses.py) đã sửa bằng **Median Smoothing + Bit-depth** và hàm `calibrate_detector_threshold(..., target_fpr=0.05)`.

#### Phòng thủ Đa tầng (*Defense-in-Depth* — *[Zhou22, Sec 4.1, Sec 6.4 & Table 4]*, Slide 58)
**[Zhou22, Table 4]** minh chứng rõ lợi thế của kết hợp đa tầng (*Compatible Defense Integration*): ghép **Stage 2 (`ens-adv-Inception-ResNet`)** với **Stage 3 (`Randomization`)** đẩy Top-1 Acc trên ImageNet lên **95.7%** (FGSM), **99.1%** (DeepFool) và **98.8%** (C&W) — vượt trội so với mọi phòng thủ đơn lẻ.

Khi ghép thêm **Stage 5 (Detector)** trong hệ thống của repo (`DefenseInDepthPipeline`), hai chỉ số đánh giá cấp hệ thống là:
- **Clean Usable Accuracy:** $\frac{1}{N} \sum_{i=1}^N \mathbb{I}[C_{\text{def}}(x_i) = y_i \;\land\; D(x_i) = 0]$ (mẫu sạch vừa đoán đúng, vừa không bị chặn nhầm).
- **Effective Protected Rate:** $\frac{1}{N} \sum_{i=1}^N \mathbb{I}[C_{\text{def}}(x'_i) = y_i \;\lor\; D(x'_i) = 1]$ (mẫu tấn công hoặc đoán đúng, hoặc bị Detector chặn kịp thời).

---

## 4. Cập Nhật Chuẩn Đánh Giá & Công Trình Mới Nhất (2023–2025)

Vì 3 bài báo khảo sát R10 dừng ở giai đoạn 2020–2022, phần này bổ sung các **tiêu chuẩn và công trình bước ngoặt từ 2023–2025** để khung metric bắt kịp hiện trạng mới nhất của lĩnh vực:

### 4.1. Tiêu chuẩn Phân loại & Thuật ngữ Chính thức — NIST AI 100-2e2025 (03/2025)
- **NIST AI 100-2e2025** (*Adversarial Machine Learning: A Taxonomy and Terminology of Attacks and Mitigations*, hoàn thiện tháng 3/2025) chuẩn hóa lại toàn bộ khung phân loại tấn công–phòng thủ, tách bạch rõ **Predictive AI (PredAI)** và **Generative AI (GenAI / Agentic AI)**, đồng thời mở rộng mục tiêu tấn công từ 3 trụ cột truyền thống (*Integrity, Availability, Privacy*) thêm **Misuse** (lạm dụng mô hình sinh) và **Supply Chain** (đầu độc mô hình nền, dữ liệu RAG, plugin), liên thông trực tiếp với **NIST AI RMF 1.0** và **MITRE ATLAS**.

### 4.2. Đột phá Trần Độ Bền Vững CV trên RobustBench (2023–2025)
- **Chuyển dịch sang đánh giá chuẩn hóa (*Slide 62*):** Thay vì dùng 1 thuật toán lặp cố định (dễ đánh giá quá cao độ an toàn — *Croce & Hein, ICML 2020*), chuẩn bắt buộc hiện nay là **AutoAttack** (*APGD-CE + APGD-DLR + FAB + Square Attack*) trên bảng xếp hạng **RobustBench** (*Croce et al., NeurIPS 2021*).
- **Huấn luyện Đối kháng kết hợp Dữ liệu Tổng hợp Diffusion (DAT):**
  - *Wang et al. (ICML 2023)* (*Better Diffusion Models Further Improve Adversarial Training*) chứng minh sử dụng hàng chục triệu ảnh tổng hợp từ mô hình Diffusion (EDM) phá vỡ trần bão hòa dữ liệu của PGD-AT truyền thống trên CIFAR-10.
  - *Bartoldson et al. (ICML 2024)* (*Adversarial Robustness Limits via Scaling-Law and Human-Alignment Studies*) cùng các kỹ thuật hậu xử lý thưa đặc trưng (*MeanSparse*, 2024) đẩy **Robust Accuracy trên CIFAR-10 ($\ell_\infty, \varepsilon=8/255$, đánh giá bằng AutoAttack)** lên mức **~73%–75%** — tăng gần gấp đôi so với mốc **44%–47%** kinh điển của *Madry et al. (ICLR 2018)*.

### 4.3. Bài học Đánh giá Thích ứng cho Thanh lọc Diffusion (2023–2025)
- Sau khi **DiffPure** (*Nie et al., ICML 2022*) mở ra hướng thanh lọc đối kháng bằng mô hình Diffusion, nghiên cứu bước ngoặt của **Lee & Kim (ICCV 2023 Oral)** (*Robust Evaluation of Diffusion-Based Adversarial Purification*) phát hiện ngay cả *AutoAttack* mặc định hay *BPDA* chuẩn vẫn **đánh giá quá cao độ an toàn** của thanh lọc ngẫu nhiên do không vượt qua được gradient phức tạp của chuỗi khử nhiễu.
- **Yêu cầu bắt buộc khi đánh giá Purification hiện đại:** Phải dùng **PGD + EOT (Expectation Over Transformation)** kết hợp lan truyền ngược toàn phần/thay thế (**Full/Surrogate Gradient Backpropagation**). Thế hệ tiếp theo như **ADBM** (*Li et al., ICLR 2025* — *Adversarial Diffusion Bridge Model*) được thiết kế và thẩm định trực tiếp theo chuẩn thích ứng khắt khe này.

### 4.4. Chuẩn hóa Metric cho Văn bản Hiện đại & LLM (2024–2025)
- Hai benchmark chuẩn hóa hàng đầu cho tấn công đối kháng/jailbreak trên LLM là **HarmBench** (*Mazeika et al., ICML 2024* — 510 hành vi độc hại trên 7 lĩnh vực) và **JailbreakBench** (*Chao et al., NeurIPS 2024* — 100 hành vi độc hại kèm 100 prompt lành tính `JBB-Behaviors`).
- **Ba nguyên tắc metric mới nổi bật:**
  1. **Chuẩn hóa hàm thẩm định ASR:** Khóa cấu hình sinh token (tránh sai lệch ASR lên tới **30%** chỉ do đổi độ dài sinh hoặc khớp chuỗi từ khóa thô) và dùng bộ phân loại thẩm định chuẩn hóa (VD: `HarmBench-Llama-2-13b-cls`).
  2. **Đo song song Over-Refusal Rate (URR / Benign Success Rate):** Đóng vai trò tương đương **FPR** của Detector — đo tỷ lệ mô hình từ chối nhầm câu hỏi hợp lệ để ngăn phòng thủ "từ chối tất cả".
  3. **Query / Token Cost:** Đo chi phí truy vấn/token của các tấn công tự động (GCG, PAIR, TAP) bên cạnh ASR.

---

## 5. Bảng Ánh Xạ 1-1: Khung Metric ↔ Mốc Nguồn ↔ Mã nguồn Repo

| Hạng mục | Metric cốt lõi | Mốc nguồn tham khảo | Mã nguồn trong Repo |
| :--- | :--- | :--- | :--- |
| **CV White-box** | `ASR`, `L∞`, `L2`, `L0`, `PSNR`, `SSIM` | $\varepsilon_\infty$: MNIST `0.3`, CIFAR-10 `8/255` (*Madry18*), ImageNet `4/255` (*RobustBench*); `ASR ≈ 100%` trên mô hình sạch (*[Zhou22, Sec 6]*); `PSNR ≥ 30 dB` + `SSIM` (*Wang04*). | [attacks.py](file:///d:/Foundation_GenAI_Demo/src/attacks.py), [attacks_extra.py](file:///d:/Foundation_GenAI_Demo/src/attacks_extra.py) |
| **CV Black-box** | `Transfer ASR`, `Square ASR`, `Avg Queries` | Transfer: `90.1%–93.1%` (*Wang21*, *Lin20* trong **[Long22]**); Queries: `< 1.000` (*Maho21* trong **[Zhou22]**). | `transfer_attack`, `square_attack` ([eval_cv_suite.py](file:///d:/Foundation_GenAI_Demo/scripts/eval_cv_suite.py)) |
| **CV Backdoor** | `Clean Acc Drop`, `Triggered Target ASR` | **BadNets** (*Gu17*): giữ Clean Acc sát gốc (`≈ 99%` MNIST / `85–93%` CIFAR-10), `ASR > 90–99%`. | `train_backdoor_model` ([train.py](file:///d:/Foundation_GenAI_Demo/scripts/train.py)) |
| **NLP Text** | `ASR`, `Avg Words Edited`, `Levenshtein Dist` | **DeepWordBug** (*Gao18*): giảm Acc ~`48–68%` (IMDB `87% → 26%`); **HotFlip** (*Ebrahimi18*): `1` ký tự đổi nhãn. | [text_domain.py](file:///d:/Foundation_GenAI_Demo/src/text_domain.py), [demo_text.py](file:///d:/Foundation_GenAI_Demo/scripts/demo_text.py) |
| **Graph GCN** | `ASR`, `Edge Budget B`, `Recovery Rate` | **Meta-attack** (*Zügner19*): sửa `5%` cạnh tăng lỗi `> 30%`; **GCN-Jaccard** (*Wu19*) lọc cạnh tương đồng thấp bảo toàn Clean Acc. | [graph_domain.py](file:///d:/Foundation_GenAI_Demo/src/graph_domain.py), [demo_graph.py](file:///d:/Foundation_GenAI_Demo/scripts/demo_graph.py) |
| **Stage 1 Certified** | `Certified Acc`, `Mean Radius R`, `Abstain %` | Công thức bán kính chặt $R = \frac{\sigma}{2}(\Phi^{-1}(\underline{p}_A) - \Phi^{-1}(\overline{p}_B))$ (*Cohen19*). | `randomized_smoothing_certify` ([defenses.py](file:///d:/Foundation_GenAI_Demo/src/defenses.py)) |
| **Stage 2 PGD-AT & Distillation** | `Clean Acc`, `PGD/C&W Robust Acc`, `Mean L2`, *Sanity Checks* | **PGD-AT** (*Madry18*): CIFAR-10 `44–47%` ($\varepsilon=8/255$); **DAT + Scaling** (*Wang23*, *Bartoldson24*): đẩy trần AutoAttack CIFAR-10 lên `~73–75%`; **Distillation** bị phá bởi C&W (*Carlini17*); *5 Sanity Checks* (*Carlini19*). | [trainer.py](file:///d:/Foundation_GenAI_Demo/src/trainer.py), [eval_cv_suite.py](file:///d:/Foundation_GenAI_Demo/scripts/eval_cv_suite.py) |
| **Stage 3 & 5 + Defense-in-Depth** | `TPR @ FPR ≤ 5%`, `ROC-AUC`, `Protected Rate` | **Feature Squeezing** (*Xu18 NDSS*): khóa `FPR ≤ 5%` trên tập sạch; **Randomization + EAT** (*Xie18*, **[Zhou22, Table 4]**): ImageNet `95.7%–99.1%`; đánh giá thích ứng Purification bắt buộc dùng **PGD+EOT** (*Lee & Kim, ICCV 2023*). | `calibrate_detector_threshold`, `DefenseInDepthPipeline` ([defenses.py](file:///d:/Foundation_GenAI_Demo/src/defenses.py)) |

---

## 6. Tài Liệu Tham Khảo (References)

1. **Xu, H., Ma, Y., Liu, H.-C., Deb, D., Liu, H., Tang, J.-L., & Jain, A. K. (2020).** *Adversarial Attacks and Defenses in Images, Graphs and Text: A Review.* International Journal of Automation and Computing, 17(2), 151–178.
2. **Long, T., Gao, Q., Xu, L., & Zhou, Z. (2022).** *A survey on adversarial attacks in computer vision: Taxonomy, visualization and future directions.* Computers & Security, 121, 102847.
3. **Zhou, S., Liu, C., Ye, D., Zhu, T., Zhou, W., & Yu, P. S. (2022).** *Adversarial Attacks and Defenses in Deep Learning: From a Perspective of Cybersecurity.* ACM Computing Surveys, 55(8), Article 163, 1–39.
4. **Goodfellow, I. J., Shlens, J., & Szegedy, C. (2015).** *Explaining and harnessing adversarial examples.* ICLR 2015.
5. **Moosavi-Dezfooli, S.-M., Fawzi, A., & Frossard, P. (2016).** *DeepFool: A simple and accurate method to fool deep neural networks.* CVPR 2016, 2574–2582.
6. **Moosavi-Dezfooli, S.-M., Fawzi, A., Fawzi, O., & Frossard, P. (2017).** *Universal adversarial perturbations.* CVPR 2017, 86–94.
7. **Carlini, N., & Wagner, D. (2017).** *Towards evaluating the robustness of neural networks.* IEEE S&P 2017, 39–57; và *Adversarial examples are not easily detected: Bypassing ten detection methods.* ACM AISec 2017, 3–14.
8. **Gu, T., Dolan-Gavitt, B., & Garg, S. (2017).** *BadNets: Identifying vulnerabilities in the machine learning model supply chain.* arXiv:1708.06733.
9. **Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018).** *Towards deep learning models resistant to adversarial attacks.* ICLR 2018.
10. **Athalye, A., Carlini, N., & Wagner, D. (2018).** *Obfuscated gradients give a false sense of security: Circumventing defenses to adversarial examples.* ICML 2018.
11. **Xu, W., Evans, D., & Qi, Y. (2018).** *Feature Squeezing: Detecting adversarial examples in deep neural networks.* NDSS 2018.
12. **Xie, C., Wang, J., Zhang, Z., Ren, Z., & Yuille, A. (2018).** *Mitigating adversarial effects through randomization.* ICLR 2018.
13. **Eykholt, K., et al. (2018).** *Robust physical-world attacks on deep learning visual classification.* CVPR 2018, 1625–1634.
14. **Gao, J., Lanchantin, J., Soffa, M. L., & Qi, Y. (2018).** *Black-box generation of adversarial text sequences to evade deep learning classifiers (DeepWordBug).* IEEE SPW 2018, 50–56.
15. **Ebrahimi, J., Rao, A., Lowd, D., & Dou, D. (2018).** *HotFlip: White-box adversarial examples for text classification.* ACL 2018.
16. **Jia, R., & Liang, P. (2017).** *Adversarial examples for evaluating reading comprehension systems.* EMNLP 2017.
17. **Zügner, D., Akbarnejad, A., & Günnemann, S. (2018).** *Adversarial attacks on neural networks for graph data (Nettack).* ACM SIGKDD 2018; và **Zügner & Günnemann (2019)**, *Adversarial attacks on graph neural networks via meta learning.* ICLR 2019.
18. **Wu, H., Wang, C., Tyshetskiy, Y., Docherty, A., Lu, K., & Zhu, L. (2019).** *Adversarial examples for graph data: Deep insights into attack and defense (GCN-Jaccard).* IJCAI 2019, 4816–4823.
19. **Cohen, J. M., Rosenfeld, E., & Kolter, J. Z. (2019).** *Certified adversarial robustness via randomized smoothing.* ICML 2019.
20. **Carlini, N., Athalye, A., Papernot, N., Brendel, W., Rauber, J., Tsipras, D., Goodfellow, I., Madry, A., & Kurakin, A. (2019).** *On Evaluating Adversarial Robustness.* arXiv:1902.06705.
21. **Su, J., Vargas, D. V., & Sakurai, K. (2019).** *One pixel attack for fooling deep neural networks.* IEEE TEVC 23(5), 828–841.
22. **Croce, F., & Hein, M. (2020).** *Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks (AutoAttack).* ICML 2020; và **Croce et al. (2021)**, *RobustBench: a standardized adversarial robustness benchmark.* NeurIPS 2021.
23. **Andriushchenko, M., Croce, F., Flammarion, N., & Hein, M. (2020).** *Square Attack: A query-efficient black-box adversarial attack via random search.* ECCV 2020.
24. **Lin, J., et al. (2020)** (*SI-NI-TI-DIM*, ICLR 2020); **Wang, X., & He, K. (2021)** (*Variance Tuning*, CVPR 2021); **Maho, T., et al. (2021)** (*SurFree*, CVPR 2021).
25. **Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004).** *Image quality assessment: From error visibility to structural similarity (SSIM).* IEEE Transactions on Image Processing, 13(4), 600–612.
26. **Nie, W., Guo, B., Huang, Y., Xiao, C., Vahdat, A., & Anandkumar, A. (2022).** *Diffusion models for adversarial purification (DiffPure).* ICML 2022.
27. **Wang, Z., Pang, T., Du, C., Lin, M., Liu, W., & Yan, S. (2023).** *Better diffusion models further improve adversarial training.* ICML 2023.
28. **Lee, M., & Kim, D. (2023).** *Robust evaluation of diffusion-based adversarial purification.* ICCV 2023 (Oral).
29. **Bartoldson, B. R., Diffenderfer, J., Parasyris, K., & Kailkhura, B. (2024).** *Adversarial robustness limits via scaling-law and human-alignment studies.* ICML 2024.
30. **Mazeika, M., Phan, L., Yin, X., Zou, A., Wang, Z., Mu, N., Sakhaee, E., Li, N., Basart, S., Li, B., Forsyth, D., & Hendrycks, D. (2024).** *HarmBench: A standardized evaluation framework for automated red teaming and robust refusal.* ICML 2024.
31. **Chao, P., Debenedetti, E., Robey, A., Andriushchenko, M., Croce, F., Sehwag, V., Dobriban, E., Flammarion, N., Pappas, G. J., Tramèr, F., Hassani, H., & Wong, E. (2024).** *JailbreakBench: An open robustness benchmark for jailbreaking large language models.* NeurIPS 2024 (Datasets & Benchmarks Track).
32. **Li, X., Sun, W., Chen, H., Li, Q., Liu, Y., He, Y., Shi, J., & Hu, X. (2025).** *ADBM: Adversarial diffusion bridge model for reliable adversarial purification.* ICLR 2025.
33. **NIST (2025).** *Adversarial Machine Learning: A Taxonomy and Terminology of Attacks and Mitigations (NIST AI 100-2e2025).* National Institute of Standards and Technology, March 2025.

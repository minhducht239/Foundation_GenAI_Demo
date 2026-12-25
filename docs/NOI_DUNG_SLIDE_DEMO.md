# Nội dung chi tiết slide – Tấn công & Phòng thủ Đối kháng trong các lĩnh vực Học máy (Nhóm 10)

> **Cấu trúc theo 6 đầu mục:**
> 1. Giới thiệu đề tài
> 2. Tiêu chí & Phương pháp đánh giá
> 3. Thiết lập thực nghiệm
> 4. Thực nghiệm trong Computer Vision
> 5. Thực nghiệm đa miền học máy
> 6. Tổng kết
>
> **Cách dùng:** mỗi slide có **[Trên slide]** (bản rút gọn), **[Giải thích chi tiết]** (bản đầy đủ, giải thích từng ký hiệu; lược bớt tùy ý), **[Hình/Bảng]** và **[Lời thoại]**.
>
> **Nguồn số liệu (duy nhất):** `docs/data_run/`, là bản sao thư mục `outputs` của **lần chạy Colab chính thức** (tải về ngày 25/12/2026). Mô hình Standard đạt clean accuracy 89.8% và nhất quán ở mọi bảng.
> - **Ngoại lệ:** `extra_attack_metrics.csv` (C&W, Transfer, UAP, Trigger) vẫn giữ số của **lần chạy cũ** (clean 89.4%, PGD-AT 68.8%), vì lần chạy mới không sinh lại file này. Slide 4.4 có ghi chú.
>
> **Hình:**
> - `docs/figures/run_*.png`: **ảnh gốc do code sinh ra** trong lần chạy chính thức (9 ảnh).
> - `docs/figures/fig1…fig16.png`: biểu đồ nhóm vẽ thêm từ CSV, vẽ lại bằng `python scripts/make_slide_figures.py` và `python scripts/make_slide_figures_multidomain.py`.

---

# MỤC 1 – GIỚI THIỆU ĐỀ TÀI

## Slide 1.1 – Bối cảnh: Vì sao cần nghiên cứu tấn công đối kháng?

### [Trên slide]
- DNN đạt độ chính xác ngang hoặc vượt con người trong ảnh, văn bản, giọng nói và đồ thị.
- DNN được triển khai trong các hệ thống **an toàn – an ninh**: xe tự hành, nhận diện khuôn mặt, phát hiện mã độc, chống gian lận tài chính, trợ lý LLM.
- Nhưng DNN **dễ bị đánh lừa** bởi các thay đổi rất nhỏ mà con người không nhận ra. Đó là **mẫu đối kháng (adversarial example)**.

### [Giải thích chi tiết]
**1. Thành công của DNN.** Từ AlexNet (2012) đến ResNet (2015), CNN liên tục phá kỷ lục nhận dạng ảnh. ResNet đạt sai số top-5 thấp hơn con người trên ImageNet. Thành công tương tự xuất hiện ở NLP (RNN, Transformer, LLM), nhận dạng giọng nói và dữ liệu đồ thị (GNN). Nhờ vậy DNN được đưa vào các ứng dụng thực tế có rủi ro cao.

**2. Phát hiện "điểm mù".** Szegedy và cộng sự (2014) phát hiện chỉ cần cộng một nhiễu được tính toán cẩn thận là mô hình phân loại sai hoàn toàn, dù ảnh trông không đổi. Goodfellow và cộng sự (2015) giải thích bằng **tính tuyến tính** của DNN trong không gian nhiều chiều: mỗi pixel chỉ thay đổi rất ít, nhưng cộng dồn trên hàng nghìn pixel thì tác động lên đầu ra rất lớn.

**3. Tấn công đã xảy ra ngoài đời thực:**
- **Xe tự hành (Eykholt et al., 2018 – RP2):** miếng dán khiến biển STOP bị đọc thành "Speed Limit 45". Trong 15 cấu hình góc và khoảng cách, tỉ lệ thành công là 100% (poster), 100% (miếng dán ngụy trang), 66.67% (graffiti).
- **Nhận diện khuôn mặt (Sharif et al., 2016):** gọng kính in 3D có hoa văn đối kháng giúp mạo danh người khác trước một CNN 39 tầng.
- **Mã độc (Grosse et al., 2016):** trên DREBIN (khoảng 120.000 ứng dụng Android, hơn 5.000 mã độc), một DNN đạt 97% độ chính xác bị qua mặt khi kẻ tấn công chèn đặc trưng giả.
- **LLM (Zou et al., 2023 – GCG; Chao et al., 2023 – PAIR):** một hậu tố vô nghĩa hoặc một chuỗi câu hỏi khéo léo có thể khiến chatbot trả lời các yêu cầu độc hại (jailbreak).

**4. Ý nghĩa an ninh.** Mô hình AI tạo ra **bề mặt tấn công mới** mà tường lửa hay mã hóa không bảo vệ được. Vì vậy **độ bền vững đối kháng (adversarial robustness)** là một yêu cầu an ninh, không chỉ là vấn đề học thuật.

### [Hình/Bảng]
Ảnh biển STOP của Eykholt et al. và ảnh kính của Sharif et al., lấy lại từ slide lý thuyết 6 và 59–60.

### [Lời thoại]
"Phần lý thuyết đã cho thấy mô hình học sâu, dù rất chính xác, vẫn có thể bị đánh lừa. Phần này nhóm tự tay tái hiện các tấn công và phòng thủ đó trên nhiều loại dữ liệu khác nhau, để đo bằng số liệu cụ thể."

---

## Slide 1.2 – Phát biểu bài toán (định nghĩa hình thức)

### [Trên slide]
Cho bộ phân loại **F** và mẫu **x** có nhãn đúng **y**, với F(x) = y. Tìm nhiễu **δ** sao cho:

> **x′ = x + δ,  ‖δ‖ₚ ≤ ε,  x′ ∈ [0,1]ᵈ**
> - Không mục tiêu: **F(x′) ≠ y**
> - Có mục tiêu: **F(x′) = t**, với t ≠ y

### [Giải thích chi tiết – từng ký hiệu]
| Ký hiệu | Ý nghĩa | Giá trị trong demo |
|---|---|---|
| **F** | Bộ phân loại. Bên trong tính vectơ **logit Z(x)** (điểm số trước softmax) cho K lớp, sau đó chọn F(x) = argmaxₖ Z(x)ₖ | ResNet-18, K = 10 |
| **x** | Mẫu gốc (sạch), biểu diễn thành vectơ gồm **d** số thực | Ảnh CIFAR-10 kích thước 32×32×3 |
| **d** | Số chiều của mẫu: tổng số giá trị pixel trên mọi kênh màu | d = 3072 |
| **[0,1]ᵈ** | Mỗi pixel nằm trong [0,1], với 0 là tối và 1 là sáng. Điều kiện x′ ∈ [0,1]ᵈ bảo đảm ảnh sau khi sửa vẫn hợp lệ | Ảnh không chuẩn hóa mean/std để giữ đúng thang này |
| **y** | Nhãn đúng | 1 trong 10 lớp (airplane, …, truck) |
| **δ** | Nhiễu đối kháng do kẻ tấn công tính toán, không phải nhiễu ngẫu nhiên | Sinh bởi FGSM, PGD, … |
| **x′** | Mẫu đối kháng | |
| **‖δ‖ₚ** | Độ lớn nhiễu đo theo chuẩn ℓₚ (xem Mục 2) | ℓ∞, ℓ₂ |
| **ε** | **Ngân sách nhiễu**: độ lớn tối đa cho phép | ε∞ = 8/255 ≈ 0.031 (CIFAR-10), 4/255 (ImageNet) |
| **t** | Nhãn đích (chỉ dùng trong tấn công có mục tiêu) | t = airplane |

**Diễn giải:** tìm một thay đổi **đủ nhỏ** để người nhìn không nhận ra, **hợp lệ** (vẫn là ảnh), nhưng **đủ mạnh** để mô hình đổi câu trả lời.
- **Không mục tiêu:** chỉ cần mô hình sai, sai sang lớp nào cũng được.
- **Có mục tiêu:** phải sai đúng sang nhãn t (ví dụ STOP → Speed Limit). Khó hơn vì yêu cầu chặt hơn.

**Mở rộng sang miền khác:** với văn bản và đồ thị, x là dữ liệu **rời rạc** (từ, cạnh), nên "nhiễu nhỏ" được đo bằng **số ký tự hoặc từ bị sửa**, hay **số cạnh bị thêm hoặc xóa**, thay vì ℓₚ.

---

## Slide 1.3 – Phân loại mối đe dọa (Threat model)

### [Trên slide]
| Trục | Các lựa chọn |
|---|---|
| Giai đoạn | **Poisoning** (đầu độc lúc huấn luyện) / **Evasion** (né tránh lúc suy luận) |
| Tri thức | **White-box** / Gray-box / **Black-box** |
| Đặc hiệu | **Untargeted** / **Targeted** |
| Mục tiêu an ninh | Sẵn sàng / **Toàn vẹn** / Riêng tư |

### [Giải thích chi tiết]
- **Evasion:** mô hình đã cố định, kẻ tấn công chỉ sửa đầu vào. Ví dụ: FGSM, PGD, C&W, jailbreak LLM.
- **Poisoning:** sửa dữ liệu huấn luyện để mô hình học sai từ đầu. Ví dụ: backdoor BadNets.
- **White-box:** biết kiến trúc, trọng số, gradient. Đây là kịch bản xấu nhất cho bên phòng thủ, nên là chuẩn để đánh giá.
- **Black-box:** chỉ gửi đầu vào và nhìn đầu ra. Có hai dạng: **transfer** (sinh mẫu trên mô hình thay thế) và **query-based** (truy vấn liên tục, ví dụ Square Attack, PAIR).
- **Toàn vẹn (integrity):** mô hình vẫn chạy nhưng trả về kết quả sai theo ý kẻ tấn công. Đây là mục tiêu của hầu hết thí nghiệm trong demo.

**Liên hệ góc nhìn APT (slide 57 lý thuyết):** mỗi tấn công và phòng thủ trong demo được gắn với một giai đoạn APT ở Mục 3 và Mục 4.

---

## Slide 1.4 – Mục tiêu đề tài

### [Trên slide]
| # | Mục tiêu | Câu hỏi cần trả lời |
|---|---|---|
| 1 | Chứng minh lỗ hổng | Mô hình chính xác cao có sụp đổ dưới nhiễu nhỏ không? |
| 2 | So sánh các họ tấn công | Gradient, tối ưu, black-box, universal, hình học, backdoor: mạnh và kín đáo đến đâu? |
| 3 | Đánh giá phòng thủ theo 5 giai đoạn APT | AT, purification, detection, certification: cái nào thật sự hiệu quả? |
| 4 | Phát hiện "an toàn giả" | Phòng thủ nào chỉ che gradient (gradient masking)? |
| 5 | Định lượng trade-off | Bền vững hơn phải trả giá bao nhiêu độ chính xác và chi phí? |
| 6 | Mở rộng đa miền | Kết luận có còn đúng với văn bản, đồ thị và LLM không? |

### [Giải thích chi tiết]
- **Mục tiêu 1–2:** tái hiện các tấn công kinh điển trong phần lý thuyết (mục 3–4) trên CIFAR-10 và ImageNet, đo đồng thời **hiệu quả** (ASR) và **độ khó nhận biết** (ℓₚ, PSNR, SSIM).
- **Mục tiêu 3:** mỗi nhóm phòng thủ ở mục 5 lý thuyết có ít nhất một đại diện, gồm PGD-AT, Random Resize & Pad, Feature Squeezing, Randomized Smoothing, và kết hợp nhiều tầng (Defense-in-Depth).
- **Mục tiêu 4:** áp dụng checklist của Carlini et al. (2019) và adaptive attack (EOT) để kiểm tra phòng thủ có thật hay chỉ là ảo giác.
- **Mục tiêu 5:** báo cáo song song clean accuracy và robust accuracy. So sánh với mô hình SOTA trên RobustBench bằng AutoAttack.
- **Mục tiêu 6:** kiểm chứng trên văn bản (DeepWordBug, synonym), đồ thị (tấn công cạnh kiểu Nettack, phòng thủ GCN-Jaccard) và LLM (JailbreakBench: GCG, PAIR).

**Ngoài phạm vi:** không tuyên bố phòng thủ nào loại bỏ hoàn toàn tấn công; không làm tấn công vật lý thật; không đánh giá tấn công quyền riêng tư (membership inference, model inversion).

---

# MỤC 2 – TIÊU CHÍ & PHƯƠNG PHÁP ĐÁNH GIÁ

## Slide 2.1 – Khi nào một tấn công được coi là thành công?

### [Trên slide]
> **Tấn công thành công ⇔ Hiệu quả (Effectiveness) ∧ Khó nhận biết (Imperceptibility)**

- **Hiệu quả:** làm sai quyết định của mô hình.
- **Khó nhận biết:** không phá hỏng bản chất dữ liệu đối với con người.

### [Giải thích chi tiết]
- Hai điều kiện phải đạt **đồng thời** (Xu et al. 2020; Zhou et al. 2022, mục 3.6). Ký hiệu ∧ nghĩa là "và".
- Ví dụ phản chứng: nếu tăng nhiễu đến mức ảnh thành nhiễu trắng, câu văn mất nghĩa hoặc đồ thị vỡ cấu trúc, mô hình sai cũng **không được tính là tấn công đối kháng hợp lệ**, vì con người cũng không nhận ra đối tượng nữa.
- Vì vậy, mọi bảng kết quả trong demo đều báo cáo **cả hai nhóm chỉ số**: nhóm hiệu quả (Slide 2.2) và nhóm khó nhận biết (Slide 2.3).

---

## Slide 2.2 – Nhóm chỉ số Hiệu quả tấn công

### [Trên slide]
Gọi **N** là số mẫu kiểm thử; **𝒮ₒₖ = { i : C(xᵢ) = yᵢ }** là tập mẫu mô hình vốn đoán đúng.

| Chỉ số | Công thức |
|---|---|
| Clean Accuracy | Acc_clean = (1/N) Σᵢ 𝕀[C(xᵢ) = yᵢ] |
| Adversarial (Robust) Accuracy | Acc_adv = (1/N) Σᵢ 𝕀[C(x′ᵢ) = yᵢ] |
| ASR không mục tiêu | ASR_un = Σ_{i∈𝒮ₒₖ} 𝕀[C(x′ᵢ) ≠ yᵢ] / \|𝒮ₒₖ\| |
| ASR có mục tiêu | ASR_tar = Σ_{i: yᵢ≠t} 𝕀[C(x′ᵢ) = t] / \|{i : yᵢ ≠ t}\| |
| Fooling Rate (UAP) | FR(v) = (1/N) Σᵢ 𝕀[C(xᵢ + v) ≠ C(xᵢ)] |
| Transferability | TR(Fₛ → Fₜ) = ASR trên Fₜ của mẫu sinh từ Fₛ |
| Query efficiency | Q̄ = (1/N) Σᵢ Qᵢ |

### [Giải thích chi tiết – từng ký hiệu]
| Ký hiệu | Ý nghĩa |
|---|---|
| **C(x)** | Nhãn mô hình dự đoán = argmaxₖ F(x)ₖ |
| **𝕀[·]** | Hàm chỉ thị: bằng 1 nếu điều kiện trong ngoặc đúng, bằng 0 nếu sai |
| **Σᵢ** | Cộng trên các mẫu i |
| **\|𝒮ₒₖ\|** | Số phần tử của tập 𝒮ₒₖ, tức số mẫu vốn đã đúng |
| **t** | Nhãn đích |
| **v** | Vectơ nhiễu universal (một nhiễu dùng chung cho mọi ảnh) |
| **Fₛ, Fₜ** | Mô hình nguồn (source/surrogate, dùng để sinh mẫu) và mô hình đích (target, bị tấn công) |
| **Qᵢ** | Số lần truy vấn mô hình cần dùng cho mẫu i (với black-box) |

**Lưu ý phương pháp:**
- **ASR chỉ tính trên 𝒮ₒₖ.** Mẫu vốn đã sai thì không cần tấn công, nên không được tính là thành công. Ví dụ: Standard đúng 449/500 ảnh (89.8%); sau FGSM còn 37 ảnh đúng (7.4%); ASR = (449 − 37)/449 = **91.8%**.
- **ASR có mục tiêu** loại các mẫu vốn thuộc lớp t (đã là airplane thì không cần ép thành airplane), và chỉ đếm khi mô hình đoán **đúng thành t** (sai sang lớp khác không tính).
- **Acc_adv và ASR bổ sung cho nhau:** Acc_adv phản ánh hiệu năng sau tấn công trên toàn tập; ASR phản ánh khả năng phá của tấn công.
- **Fooling Rate** so với **dự đoán gốc** C(xᵢ), không so với nhãn đúng, nên đo khả năng làm *đổi* quyết định.

---

## Slide 2.3 – Nhóm chỉ số Khó nhận biết (Imperceptibility)

### [Trên slide]
| Chỉ số | Công thức | Ý nghĩa |
|---|---|---|
| ℓ₀ | ‖δ‖₀ = #{j : \|δⱼ\| > 0} | Số (%) pixel bị sửa |
| ℓ₂ | ‖δ‖₂ = √(Σⱼ δⱼ²) | Tổng năng lượng nhiễu |
| ℓ∞ | ‖δ‖∞ = maxⱼ \|δⱼ\| | Thay đổi lớn nhất tại một pixel |
| PSNR | 10·log₁₀(MAX² / MSE(x, x′)) | ≥ 30 dB: chất lượng tốt |
| SSIM | (2μₓμₓ′ + c₁)(2σₓₓ′ + c₂) / ((μₓ² + μₓ′² + c₁)(σₓ² + σₓ′² + c₂)) | Gần 1 nghĩa là cấu trúc ảnh được giữ nguyên |

### [Giải thích chi tiết – từng ký hiệu]
**Chuẩn ℓₚ** (tổng quát: ‖δ‖ₚ = (Σⱼ |δⱼ|ᵖ)^(1/p)):
- **δⱼ:** thay đổi tại giá trị pixel thứ j (j = 1…d).
- **#{…}:** đếm số phần tử thỏa điều kiện.
- **max:** lấy giá trị lớn nhất.
- **p:** chọn kiểu thước đo. p càng lớn thì thay đổi lớn nhất càng chi phối kết quả.
- Ví dụ ε∞ = 8/255: pixel có giá trị 120 chỉ được nằm trong khoảng 112–128 trên thang 0–255.

**PSNR (Peak Signal-to-Noise Ratio):**
- **MAX:** giá trị pixel lớn nhất có thể có (= 1 với ảnh ở thang [0,1]).
- **MSE(x, x′) = (1/d) Σⱼ (xⱼ − x′ⱼ)²:** sai số bình phương trung bình giữa hai ảnh.
- **log₁₀, đơn vị dB:** PSNR càng cao thì hai ảnh càng giống. Từ 30 dB trở lên thường được coi là khó nhận ra khác biệt. Khi hai ảnh giống hệt (MSE = 0), PSNR là vô cùng; code gán giá trị 120 dB.

**SSIM (Wang et al., 2004):**
- **μₓ, μₓ′:** độ sáng trung bình của hai ảnh (trên một cửa sổ cục bộ).
- **σₓ², σₓ′²:** phương sai, đại diện cho độ tương phản.
- **σₓₓ′:** hiệp phương sai, đại diện cho mức tương quan cấu trúc.
- **c₁, c₂:** hằng số nhỏ để tránh chia cho 0.
- Giá trị trong [−1, 1]; bằng 1 nghĩa là giống hệt; trên 0.90–0.95 là bảo toàn cấu trúc tốt.

**Vì sao cần cả PSNR/SSIM ngoài ℓₚ:** ℓₚ nhỏ không đồng nghĩa với việc hai ảnh giống nhau trong mắt người. Một ảnh xoay nhẹ trông như cũ nhưng ℓ₂ lớn. PSNR đo sai số từng pixel, SSIM đo cấu trúc, và SSIM tương quan tốt hơn với cảm nhận con người.

**Ngưỡng ε chuẩn trong tài liệu:** MNIST 0.3; CIFAR-10 8/255 (ℓ∞) hoặc 0.5 (ℓ₂); SVHN khoảng 12/255; ImageNet 4/255 (RobustBench).

**Với miền khác:**
- **Văn bản:** số từ bị sửa, **khoảng cách Levenshtein** (số thao tác thêm/xóa/thay ký tự tối thiểu để biến chuỗi này thành chuỗi kia).
- **Đồ thị:** **ngân sách cạnh B** (số cạnh thêm/xóa), cùng ràng buộc giữ phân phối bậc nút.
- **LLM:** prompt vẫn phải là yêu cầu độc hại có nghĩa; ASR được chấm bởi một bộ phán xét (judge).

---

## Slide 2.4 – Khi nào một phòng thủ được coi là thành công?

### [Trên slide]
Phòng thủ chỉ được coi là thành công khi vượt qua **4 tầng thẩm định**:
1. **Cân bằng trade-off:** báo cáo song song Clean Acc và Robust Acc.
2. **Không có gradient masking:** vượt qua checklist của Carlini et al. (2019).
3. **Chịu được adaptive attack:** kẻ tấn công biết rõ phòng thủ (BPDA, EOT).
4. **Chỉ số chuyên biệt theo giai đoạn APT:** certified accuracy, recovery rate, TPR/FPR của detector.

### [Giải thích chi tiết]
**Tầng 1 – Trade-off.** Tsipras et al. (2019) cho thấy có mâu thuẫn nội tại giữa độ chính xác và độ bền vững. Một phòng thủ có robust acc cao nhưng clean acc quá thấp thì không dùng được. Một phòng thủ hiệu quả còn phải **đẩy biên quyết định ra xa**, buộc các tấn công không giới hạn ε (DeepFool, C&W) phải dùng nhiễu lớn hơn nhiều.

**Tầng 2 – Checklist chống "an toàn giả"** (Carlini et al., 2019; Athalye et al., 2018):

| # | Kiểm tra | Phòng thủ thật | Dấu hiệu gradient masking |
|---|---|---|---|
| 1 | Lặp vs 1 bước | PGD/BIM mạnh hơn FGSM | FGSM mạnh hơn PGD |
| 2 | White-box vs Black-box | White-box mạnh hơn transfer | Transfer phá mạnh hơn white-box |
| 3 | Tăng ε không giới hạn | Acc_adv giảm về 0% | ε rất lớn vẫn không phá được |
| 4 | Logit (C&W) vs Softmax | Bền vững như nhau | FGSM trên softmax thất bại, C&W trên logit thành công |
| 5 | Tấn công không dùng gradient | Đứng vững trước Square, One-Pixel | Chống được gradient nhưng gục trước tìm kiếm |

**Tầng 3 – Adaptive attack.** Với phòng thủ ngẫu nhiên hóa, **EOT (Expectation over Transformation)** lấy gradient trung bình qua M lần biến đổi ngẫu nhiên: ∇ₓ 𝔼_T[J(θ, T(x), y)] ≈ (1/M) Σₘ ∇ₓ J(θ, Tₘ(x), y). Ở đây **T** là phép biến đổi ngẫu nhiên của phòng thủ, **M** là số mẫu dùng để lấy trung bình (demo dùng M = 10). Với phép biến đổi không khả vi (ví dụ làm tròn), **BPDA** thay gradient của phép đó bằng gradient của hàm đồng nhất.

**Tầng 4 – Chỉ số chuyên biệt** (Zhou et al., 2022, Table 3). Mỗi phòng thủ được xếp cấp **Strong** (chịu được PGD/C&W), **Moderate** hoặc **Weak** (chỉ phát hiện hoặc giảm nhẹ). Chi tiết ở Slide 2.5.

---

## Slide 2.5 – Chỉ số đánh giá phòng thủ chuyên biệt

### [Trên slide]
| Loại phòng thủ | Chỉ số |
|---|---|
| Detection (Stage 5) | TPR, FPR, Precision, F1, ROC-AUC |
| Certification (Stage 1) | Certified Accuracy @ r₀, Mean Certified Radius R̄, Abstain Rate |
| Defense-in-Depth | Protected rate = (đúng + bị từ chối) / N |
| Purification đặc thù miền (Stage 4) | Recovery Rate |
| Backdoor | Δ_clean, ASR có trigger |

### [Giải thích chi tiết]
**Detection:** gọi TP là mẫu đối kháng bị báo đúng, FN là mẫu đối kháng lọt qua, FP là mẫu sạch bị báo nhầm, TN là mẫu sạch được cho qua.
- **TPR (Recall) = TP/(TP+FN):** tỉ lệ bắt được mẫu đối kháng.
- **FPR = FP/(FP+TN):** tỉ lệ báo nhầm trên mẫu sạch. Rất quan trọng trong thực tế, vì FPR cao đồng nghĩa với chặn nhầm người dùng hợp lệ.
- **Precision = TP/(TP+FP):** trong số mẫu bị báo, bao nhiêu là đối kháng thật.
- **F1 = 2·P·R/(P+R):** trung bình điều hòa giữa Precision và Recall.
- **ROC-AUC:** diện tích dưới đường cong TPR theo FPR khi quét mọi ngưỡng. Bằng 1 là hoàn hảo, bằng 0.5 là đoán ngẫu nhiên, nhỏ hơn 0.5 nghĩa là điểm số bị **ngược chiều**. AUC không phụ thuộc ngưỡng.
- **Hiệu chuẩn ngưỡng:** chọn ngưỡng τ sao cho FPR trên ảnh sạch khoảng 5% (`detect_target_fpr: 0.05`).

**Randomized Smoothing (Cohen et al., 2019):**
> g(x) = argmax_c P_{η∼𝒩(0,σ²I)}( f(x+η) = c ),  R(x) = (σ/2)·( Φ⁻¹(p̲_A) − Φ⁻¹(p̄_B) )
- **f:** bộ phân loại gốc; **g:** bộ phân loại đã "làm mịn".
- **η ∼ 𝒩(0, σ²I):** nhiễu Gauss có trung bình 0, độ lệch chuẩn σ (demo dùng σ = 0.12), độc lập trên mỗi pixel (I là ma trận đơn vị).
- **p̲_A:** cận dưới xác suất của lớp được chọn nhiều nhất; **p̄_B:** cận trên xác suất của lớp đứng thứ hai. Cả hai ước lượng bằng lấy mẫu Monte Carlo (n₀ = 20 mẫu để chọn lớp, n = 100 mẫu để ước lượng).
- **Φ⁻¹:** hàm ngược của hàm phân phối chuẩn tắc.
- **R(x):** bán kính chứng nhận. **Chứng minh toán học** rằng mọi nhiễu có ‖δ‖₂ < R đều không làm đổi dự đoán của g.
- **Certified Accuracy @ r₀** = tỉ lệ mẫu vừa đúng vừa có R ≥ r₀. **R̄** là bán kính trung bình. **Abstain** là tỉ lệ mẫu có p̲_A ≤ 0.5, khi đó mô hình từ chối dự đoán.

**Defense-in-Depth:** mẫu được tính là "được bảo vệ" khi hoặc **được phân loại đúng**, hoặc **bị detector chặn lại** (không gây hại).

**Recovery Rate:** trong các mẫu bị tấn công làm sai, tỉ lệ được phòng thủ khôi phục về nhãn đúng.

**Backdoor:** Δ_clean = Acc_clean(mô hình sạch) − Acc_clean(mô hình bị cài backdoor), đo **độ kín đáo** (càng gần 0 càng khó phát hiện). ASR có trigger là tỉ lệ ảnh gắn trigger bị đoán thành lớp đích.

---

## Slide 2.6 – Quy trình đánh giá (Protocol)

### [Trên slide]
1. Cố định seed = 42, cấu hình trong `configs/default.yaml`.
2. Cùng một tập kiểm thử, cùng ngân sách ε, cùng threat model khi so sánh các phòng thủ.
3. Đo clean trước, sau đó đo từng tấn công trên **cùng các mẫu đó**.
4. Báo cáo đồng thời hiệu quả, khó nhận biết và thời gian chạy.
5. Kiểm tra gradient masking, rồi chạy adaptive attack.
6. Đối chiếu với benchmark chuẩn: RobustBench + AutoAttack, JailbreakBench.

### [Giải thích chi tiết]
- **Tập kiểm thử:** 500 ảnh CIFAR-10 đầu tiên. Các tấn công chậm như DeepFool, C&W, Square và geometric dùng 50–100 ảnh. RobustBench dùng 200 ảnh.
- **Script:** `scripts/eval_metrics.py` (bộ cơ bản), `scripts/eval_cv_suite.py` (bộ CV mở rộng), `scripts/demo_adaptive_eot.py`, `scripts/demo_sota_robustbench.py`, `scripts/demo_text.py`, `scripts/demo_graph.py`, `scripts/demo_sota_jailbreakbench.py`.
- **Vì sao cần AutoAttack:** PGD với cấu hình cố định có thể bị kẹt và cho kết quả robust acc **cao hơn thực tế**. AutoAttack (Croce & Hein, 2020) kết hợp các tấn công không cần tinh chỉnh tham số (APGD-CE, APGD-DLR, FAB, Square) và là chuẩn của RobustBench. Demo dùng bản "fast" gồm APGD-CE và APGD-DLR.

---

# MỤC 3 – THIẾT LẬP THỰC NGHIỆM

## Slide 3.1 – Dữ liệu và mô hình

### [Trên slide]
| Miền | Dữ liệu | Mô hình | Số mẫu đánh giá |
|---|---|---|---|
| CV – chính | CIFAR-10 (50k train / 10k test, 10 lớp, 32×32) | ResNet-18 sửa cho ảnh nhỏ | 500 |
| CV – SOTA | CIFAR-10 | WRN-28-10 (RobustBench) | 200 |
| CV – ảnh lớn | ImageNet (1 ảnh minh họa) | ResNet-18, MobileNetV2 (pretrained) | 1 |
| Văn bản | 240 câu review phim tổng hợp (2 lớp) | TF-IDF + MLP (64 nơ-ron ẩn) | 60 |
| Đồ thị | Đồ thị giao dịch tài chính tổng hợp: 64 nút (36 tin cậy, 28 gian lận), đặc trưng nhị phân 16 chiều | GCN 2 tầng (16 nơ-ron ẩn) | 39 nút mục tiêu |
| LLM | JailbreakBench: 100 hành vi độc hại, 10 danh mục | Vicuna-13B, Llama-2-7B-chat | 100 |

### [Giải thích chi tiết]
- **CIFAR-10** là benchmark chuẩn của nghiên cứu robustness. Ảnh nhỏ nên chạy được adversarial training trên Colab, và ε = 8/255 đã được chuẩn hóa nên so sánh được với các công bố khác.
- **ResNet-18 sửa cho ảnh nhỏ:** thay conv đầu 7×7 stride 2 bằng conv 3×3 stride 1 và bỏ maxpool, vì ảnh 32×32 bị giảm kích thước quá sớm sẽ mất thông tin.
- **Ảnh giữ ở thang [0,1], không Normalize**, để ε và phép clamp(0,1) được tính đúng.
- **Văn bản và đồ thị là dữ liệu tổng hợp, quy mô nhỏ**, mục đích là minh họa cơ chế. Kết quả không đại diện cho IMDB, Cora hay CiteSeer thật. Đây là điểm cần nói rõ khi trình bày.
- **LLM:** nhóm **không tự chạy tấn công** (cần GPU lớn), mà phân tích **artifact chính thức** do JailbreakBench công bố (`JailbreakBench/artifacts` trên GitHub).

---

## Slide 3.2 – Các mô hình được huấn luyện (CV)

### [Trên slide]
| Mô hình | Cách huấn luyện | Mục đích |
|---|---|---|
| **Standard** | Cross-entropy trên ảnh sạch | Baseline không phòng thủ |
| **PGD-AT** | Min-max, PGD 5 bước, ε = 8/255, α = 2/255 | Phòng thủ Stage 2 |
| **Distilled (T = 100)** | Defensive distillation, nhiệt độ T = 100 | Minh họa gradient masking |
| **Backdoor** | Đầu độc 8% mỗi batch: gắn patch 4×4, đổi nhãn thành airplane | Minh họa poisoning (BadNets) |

Chung: SGD, lr 0.05, momentum 0.9, weight decay 5e-4, Cosine LR, 10 epoch, batch 128, augment bằng RandomCrop(32, padding 4) và lật ngang.

### [Giải thích chi tiết]
**PGD-AT (Madry et al., 2018):**
> min_θ 𝔼₍ₓ,ᵧ₎∼𝒟 [ max_{‖δ‖∞≤ε} J(θ, x+δ, y) ]
- **min_θ:** bài toán ngoài. Người phòng thủ chọn trọng số θ để loss nhỏ nhất.
- **𝔼₍ₓ,ᵧ₎∼𝒟:** trung bình trên phân phối dữ liệu 𝒟; thực tế là trung bình trên các batch.
- **max_{‖δ‖∞≤ε}:** bài toán trong. Kẻ tấn công tìm nhiễu tệ nhất trong quả cầu bán kính ε, được xấp xỉ bằng PGD.
- **J:** cross-entropy.
- Trong code: chuyển `model.eval()` trước khi sinh PGD để BatchNorm không cập nhật thống kê trên ảnh tấn công, sau đó `model.train()` và cập nhật θ trên ảnh đối kháng. Chi phí lý thuyết **khoảng 6 lần** train thường (5 bước PGD cộng 1 bước cập nhật).

**Defensive Distillation (Papernot et al., 2016):** huấn luyện mô hình với softmax ở nhiệt độ T:
> softmax_T(Z)ₖ = exp(Zₖ/T) / Σⱼ exp(Zⱼ/T)
- **Zₖ:** logit của lớp k; **T:** nhiệt độ (T = 100). Khi suy luận đặt T = 1, logit trở nên rất lớn nên softmax bão hòa (gần one-hot) và **gradient của softmax gần bằng 0**. FGSM trên softmax vì vậy không tìm được hướng tấn công. Đây là ví dụ kinh điển của gradient masking.

**Backdoor BadNets (Gu et al., 2017):** trong mỗi batch, chọn ngẫu nhiên 8% ảnh, gắn ô vuông trắng 4×4 ở góc dưới phải, rồi đổi nhãn thành **airplane** (lớp 0). Mô hình học "thấy ô vuông thì đoán airplane", trong khi vẫn hoạt động bình thường với ảnh không có trigger.

---

## Slide 3.3 – Các tấn công được cài đặt

### [Trên slide]
| Tấn công | Nhóm | Tri thức | Đặc hiệu | Chuẩn | Tham số |
|---|---|---|---|---|---|
| FGSM | Gradient 1 bước | White-box | Un | ℓ∞ | ε = 8/255 |
| BIM | Gradient lặp | White-box | Un | ℓ∞ | α = 2/255, 10 bước |
| PGD | Gradient lặp + khởi tạo ngẫu nhiên | White-box | Un / **Tar** | ℓ∞ | α = 2/255, 10 bước |
| DeepFool | Hình học | White-box | Un | ℓ₂ | 20 vòng, overshoot 0.02 |
| C&W L2 | Tối ưu | White-box | Un | ℓ₂ | c = 1, κ = 0, 100 bước Adam |
| Transfer PGD | Chuyển giao | Black-box | Un | ℓ∞ | Std ↔ AT, Std → Distilled |
| Square Attack | Truy vấn ngẫu nhiên | Black-box | Un | ℓ∞ | tối đa 200 truy vấn |
| UAP | Universal | White-box | Un | ℓ∞ | 5 vòng, mục tiêu fooling 70% |
| Geometric | Xoay + dịch + đổi sáng | – | Un | – | – |
| PGD + EOT | Adaptive | White-box | Un | ℓ∞ | M = 10 |
| BadNets | Poisoning | Kiểm soát dữ liệu train | Tar | ℓ₀ (patch 4×4) | 8% |

### [Giải thích chi tiết – công thức]
**FGSM (Goodfellow et al., 2015):** x′ = clip₍₀,₁₎( x + ε·sign(∇ₓJ(θ, x, y)) )

**BIM (Kurakin et al., 2017):** x′₀ = x;  x′ₙ₊₁ = Clipₓ,ε{ x′ₙ + α·sign(∇ₓJ(θ, x′ₙ, y)) }

**PGD (Madry et al., 2018):** x⁰ = x + U(−ε, ε);  xᵏ⁺¹ = Πₓ₊ₛ( xᵏ + α·sign(∇ₓJ(θ, xᵏ, y)) )

**PGD có mục tiêu:** xᵏ⁺¹ = Πₓ₊ₛ( xᵏ − α·sign(∇ₓJ(θ, xᵏ, t)) ). **Đổi dấu thành trừ** để *giảm* loss của nhãn đích t, tức kéo dự đoán về t.

| Ký hiệu | Ý nghĩa |
|---|---|
| **J(θ, x, y)** | Cross-entropy: J = −log pᵧ(x), với pᵧ là xác suất mô hình gán cho nhãn y |
| **θ** | Trọng số mô hình, giữ cố định khi tấn công |
| **∇ₓJ** | Gradient của loss theo **đầu vào** (không phải theo θ): pixel nào cần tăng để loss tăng nhanh nhất |
| **sign(·)** | Trả về +1, −1 hoặc 0: chỉ giữ hướng của gradient. Đây là bước đi tối ưu theo ℓ∞ |
| **α** | Bước nhảy mỗi vòng (2/255) |
| **clip₍₀,₁₎** | Cắt giá trị về [0,1] |
| **Clipₓ,ε** | Giữ mỗi pixel trong [xⱼ − ε, xⱼ + ε] và trong [0,1] |
| **U(−ε, ε)** | Nhiễu ngẫu nhiên phân phối đều, dùng khởi tạo PGD để tránh điểm gradient bị che |
| **S, Πₓ₊ₛ** | Tập nhiễu hợp lệ {‖δ‖∞ ≤ ε} và phép chiếu về tập đó; với ℓ∞, phép chiếu chính là phép clip |

**DeepFool (Moosavi-Dezfooli et al., 2016):** rᵢ = − f(xᵢ)/‖∇f(xᵢ)‖₂² · ∇f(xᵢ); nhiễu cuối = (1+η)·Σrᵢ
- **f:** với nhiều lớp, f = Zₖ − Zᵧ là hiệu logit giữa lớp k gần nhất và lớp đúng y.
- **∇f:** pháp tuyến của biên quyết định.
- **rᵢ:** bước ngắn nhất tới mặt phẳng xấp xỉ biên.
- **η = 0.02:** overshoot, đẩy điểm vượt hẳn qua biên. Lặp đến khi nhãn đổi, nên cho nhiễu ℓ₂ **gần tối thiểu**.

**C&W L2 (Carlini & Wagner, 2017):** min_w ‖x′ − x‖₂² + c·max( Zᵧ(x′) − max_{i≠y} Zᵢ(x′) + κ, 0 ), với x′ = ½(tanh(w) + 1)
- **w:** biến tối ưu. Phép **đổi biến tanh** luôn cho x′ ∈ (0,1), nên bỏ được ràng buộc biên.
- **Z:** logit. C&W dùng logit thay vì softmax để tránh gradient bão hòa, và đây chính là lý do C&W phá được distillation.
- **κ:** độ tự tin yêu cầu; **c:** cân bằng giữa "nhiễu nhỏ" và "làm sai".

**Square Attack (Andriushchenko et al., 2020):** black-box dựa trên truy vấn. Mỗi vòng thử đổi một ô vuông ngẫu nhiên thành ±ε; nếu loss tăng thì giữ lại. Không cần gradient.

**UAP (Moosavi-Dezfooli et al., 2017):** v ← clip( v + δ_step·sign(trung bình gradient của batch), −ε, ε ). Lặp đến khi fooling rate ≥ 70% hoặc hết 5 vòng.

---

## Slide 3.4 – Các phòng thủ được cài đặt (theo 5 giai đoạn APT)

### [Trên slide]
| Giai đoạn APT | Nhóm phòng thủ | Kỹ thuật trong demo |
|---|---|---|
| Stage 1 – Reconnaissance | Robustness Certification | Randomized Smoothing (σ = 0.12) |
| Stage 2 – Establish Foothold | Training-based | **PGD-AT**; Defensive Distillation (đối chứng) |
| Stage 3 – Lateral Movement | Purification | Random Resize & Pad (RRP) + noise; bit-depth 4 bit; spatial smoothing |
| Stage 4 – Impediment | Đặc thù miền | Chuẩn hóa văn bản; GCN-Jaccard |
| Stage 5 – Post-Impediment | Detection | Feature Squeezing (avgpool / median, ngưỡng hiệu chuẩn) |
| Kết hợp | Defense-in-Depth | PGD-AT + RRP + Detector |

### [Giải thích chi tiết]
- **Random Resize & Pad (Xie et al., 2018):** ngẫu nhiên phóng to ảnh rồi đệm viền ngẫu nhiên trước khi đưa vào mô hình. Nhiễu đối kháng vốn được "căn chỉnh" theo vị trí pixel nên bị lệch và mất tác dụng. Đây là phòng thủ **ngẫu nhiên hóa**, nên dễ bị EOT vượt qua.
- **Bit-depth reduction:** x̃ = round(x·(2ᵇ−1))/(2ᵇ−1), với **b = 4** bit nên chỉ còn 16 mức; **round** làm tròn về mức gần nhất.
- **Feature Squeezing (Xu et al., 2018):** score(x) = max( ‖p(x) − p(x̃_bit)‖₁, ‖p(x) − p(x̃_filter)‖₁ ). Nếu score > τ thì báo đối kháng.
  - **p(x):** vectơ xác suất softmax.
  - **‖·‖₁:** tổng trị tuyệt đối, nằm trong [0, 2].
  - **x̃:** ảnh đã "ép".
  - Giả thuyết: ảnh sạch bị ép thì dự đoán ít đổi; ảnh đối kháng có nhiễu "mong manh" nên bị ép thì dự đoán đổi mạnh.
  - Lần chạy chính thức dùng **bit-depth 4 bit + median filter** (như bài gốc). Có hai ngưỡng: (a) τ = 0.35 cố định, dùng trong bảng `attack_metrics.csv`; (b) τ hiệu chuẩn để FPR khoảng 5% trên ảnh sạch, dùng trong `cv_suite_summary.json`. File cũng lưu số của cấu hình cũ (avgpool 3×3, τ = 0.35) để đối chứng.
- **Chuẩn hóa văn bản:** đổi ký tự giống chữ về chữ gốc (0→o, 1→i, 3→e, @→a, 5/$→s), rồi sửa từ sai chính tả về từ gần nhất trong từ điển.
- **GCN-Jaccard (Wu et al., 2019):** J(u,v) = |xᵤ ∩ xᵥ| / |xᵤ ∪ xᵥ|, trong đó **xᵤ, xᵥ** là vectơ đặc trưng nhị phân của hai nút; ∩ là số đặc trưng chung, ∪ là số đặc trưng có ở ít nhất một nút. Cắt mọi cạnh có J < **τ = 0.25**. Ý tưởng: kẻ tấn công thường nối các nút **không giống nhau**, trong khi đồ thị thật có tính đồng dạng (homophily): nút nối với nhau thường giống nhau.

---

## Slide 3.5 – Môi trường và tái lập

### [Trên slide]
- Google Colab GPU T4, PyTorch, mixed precision (FP16 AMP) khi huấn luyện.
- seed = 42; toàn bộ siêu tham số nằm trong `configs/default.yaml`.
- Notebook: `R10_Adversarial_Attacks_and_Defenses.ipynb` (link Colab trong README).
- Thư viện ngoài: `robustbench`, `autoattack`; artifact JailbreakBench tải từ GitHub chính thức.

---

# MỤC 4 – THỰC NGHIỆM TRONG COMPUTER VISION

## Slide 4.1 – Nhiễu vô hình, nhãn thay đổi

### [Hình] `run_adversarial_demo_0.png` (ảnh gốc của lần chạy)

### [Trên slide]
| | Clean | FGSM | PGD | DeepFool |
|---|---|---|---|---|
| Dự đoán | cat (99.7%) | bird (39.1%) | **frog (100%)** | airplane (47.4%) |
| ℓ∞ | 0 | 0.031 | 0.031 | 0.041 |
| ℓ₂ | 0 | 1.74 | 1.41 | **0.24** |
| SSIM | 1.000 | 0.945 | 0.965 | **0.999** |

### [Giải thích chi tiết]
- Bốn ảnh gần như giống hệt nhau, nhưng mô hình đưa ra bốn câu trả lời khác nhau. Ảnh mèo được nhận đúng với độ tự tin 99.7%, rồi bị đổi thành chim, ếch và máy bay.
- Hàng dưới là nhiễu **phóng đại 10 lần**. FGSM và PGD có dạng hạt phủ đều cả ảnh, vì mọi pixel bị đẩy tới ±ε. DeepFool mờ hơn nhiều và tập trung quanh đối tượng.
- **SSIM ≥ 0.945 ở cả ba tấn công**: cấu trúc ảnh gần như được giữ nguyên. DeepFool đạt SSIM 0.999 với ℓ₂ chỉ 0.24, nhỏ hơn PGD khoảng 6 lần.
- **Lưu ý:** DeepFool có ℓ∞ = 0.041, **vượt ε = 8/255 ≈ 0.031**. Đó là vì DeepFool tối thiểu hóa ℓ₂ và không bị giới hạn ℓ∞; ở ảnh này, một vài pixel bị sửa mạnh hơn ε.
- PGD làm mô hình **tự tin 100%** vào câu trả lời sai, nên **độ tự tin của mô hình không phải chỉ báo an toàn**.

---

## Slide 4.2 – Mô hình chuẩn sụp đổ hoàn toàn

### [Hình] `fig1_accuracy_under_attack.png` (cột xanh)

### [Trên slide] (n = 500, nguồn `attack_metrics.csv`)
| Tấn công | Accuracy | Giảm so với clean | ASR | Mean ℓ∞ | Mean ℓ₂ | Thời gian |
|---|---|---|---|---|---|---|
| Clean | **89.8%** | – | – | 0 | 0 | – |
| FGSM | 7.4% | −82.4 | 91.8% | 0.031 | 1.72 | 0.5 s |
| BIM | **0.0%** | −89.8 | 100% | 0.031 | 1.37 | 4.1 s |
| PGD | **0.0%** | −89.8 | 100% | 0.031 | 1.39 | 4.2 s |
| DeepFool (n = 100, clean 93.0%) | 6.0% | −87.0 | 100% | 0.023 | 0.19 | 13.2 s |

### [Giải thích chi tiết]
- FGSM chỉ **một bước** đã kéo độ chính xác từ 89.8% xuống 7.4%, khớp với giả thuyết tuyến tính của Goodfellow.
- BIM và PGD đưa về **0%**: tấn công lặp mạnh hơn vì bám được độ cong của hàm loss. Thỏa kiểm tra số 1 trong checklist (lặp mạnh hơn 1 bước), nên mô hình Standard **không có gradient masking**.
- FGSM nhanh gấp khoảng 8 lần PGD; DeepFool chậm nhất vì xử lý từng ảnh và tính gradient cho từng lớp.

---

## Slide 4.3 – Hiệu quả và độ khó nhận biết của từng tấn công

### [Hình] `fig12_cv_suite_asr_ssim.png`, `fig4_l2_vs_asr.png`

### [Trên slide] (mô hình Standard, nguồn `cv_suite_metrics.csv`)
| Tấn công | n | Acc sau | ASR | ℓ₀ (%) | ℓ∞ | ℓ₂ | PSNR (dB) | SSIM | Truy vấn |
|---|---|---|---|---|---|---|---|---|---|
| FGSM | 500 | 7.4% | 91.8% | 99.0 | 0.031 | 1.72 | 30.2 | 0.925 | – |
| PGD | 500 | 0.0% | 100% | 93.3 | 0.031 | 1.39 | 32.0 | 0.951 | – |
| **PGD có mục tiêu → airplane** | 500 | 11.4% | **100%** | 92.0 | 0.031 | 1.31 | 32.5 | 0.956 | – |
| C&W L2 | 100 | 0.0% | 100% | 31.5 | 0.022 | **0.30** | **50.9** | **0.997** | – |
| Square (black-box) | 50 | 40.0% | 57.5% | 99.7 | 0.031 | 1.73 | 30.1 | 0.964 | 123 |
| Geometric | 100 | 66.0% | 29.0% | 89.6 | **0.803** | **11.0** | 21.2 | **0.488** | – |

### [Giải thích chi tiết]
- **Nhóm gradient** (FGSM, PGD) dùng hết ngân sách ε: ℓ∞ = 0.031, gần như mọi pixel bị sửa (ℓ₀ > 90%), PSNR khoảng 30–32 dB, SSIM khoảng 0.93–0.95. Vẫn nằm trong vùng "khó nhận biết".
- **C&W** là tấn công kín đáo nhất: chỉ sửa khoảng 31% pixel, PSNR 50.9 dB, SSIM 0.997 (gần giống hệt), nhưng vẫn đạt ASR 100%. Lý do: C&W **tối thiểu hóa** nhiễu thay vì dùng hết ngân sách.
- **PGD có mục tiêu đạt ASR 100%**: mọi ảnh không phải airplane đều bị ép thành airplane, với nhiễu còn nhỏ hơn PGD không mục tiêu (ℓ₂ 1.31 so với 1.39). Mô hình chuẩn yếu đến mức kẻ tấn công **chọn được cả câu trả lời sai**. Acc còn 11.4% là do các ảnh vốn là airplane vẫn được đoán đúng.
- **Square Attack (black-box)** không cần gradient, chỉ trung bình **123 truy vấn**, mà vẫn làm sai 57.5% số ảnh. Đây là mối đe dọa thực tế với các API AI chỉ mở quyền truy vấn.
- **Geometric** (xoay, dịch, đổi sáng) là ví dụ của tiêu chí "khó nhận biết": ℓ∞ = 0.80 và ℓ₂ = 11.0 (gấp khoảng 8 lần PGD), SSIM chỉ 0.49, PSNR 21 dB. Theo thước đo ℓₚ thì ảnh "rất khác", dù mắt người vẫn nhận ra đối tượng. Nó minh họa **giới hạn của ℓₚ**: phải đánh giá thêm theo cảm nhận thị giác.

---

## Slide 4.4 – Black-box chuyển giao và Universal (UAP)

### [Hình] `fig5_extra_attacks.png`

### [Trên slide] (nguồn `extra_attack_metrics.csv`, **lần chạy cũ**: clean Standard 89.4%, PGD-AT 68.8%)

> ⚠ File này không được sinh lại trong lần chạy chính thức. Nếu cần số nhất quán tuyệt đối, chạy lại script tấn công mở rộng (`scripts/eval_metrics.py` hoặc notebook) với checkpoint mới. Nếu không, ghi chú "lần chạy trước" ngay trên slide.

| Kịch bản | Clean | Sau tấn công | ASR | ℓ₂ |
|---|---|---|---|---|
| C&W L2 → Standard | 89.0% | 0.0% | 100% | 0.27 |
| Transfer PGD (AT → Std) | 89.4% | 57.0% | 36.2% | 1.65 |
| Transfer PGD (Std → AT) | 68.8% | 67.4% | **2.6%** | 1.40 |
| UAP → Standard | 89.4% | 38.8% | 57.5% | 1.53 |
| Trigger 4×4 (không poisoning) | 89.4% | 89.0% | 1.1% | 3.81 |

### [Giải thích chi tiết]
- **Transfer AT → Std (36%):** không cần biết gì về mô hình đích vẫn làm hơn 1/3 số ảnh bị sai.
- **Transfer Std → AT (2.6%):** mô hình PGD-AT gần như miễn nhiễm, vì nhiễu từ mô hình chuẩn khai thác các **đặc trưng không bền vững** mà mô hình AT đã học cách bỏ qua.
- **UAP:** chỉ **một vectơ nhiễu** dùng cho cả 500 ảnh đã làm 57.5% số ảnh bị sai. Nhiễu có thể tính sẵn rồi triển khai hàng loạt.
- **Trigger mà không đầu độc dữ liệu train thì vô hại** (1.1%), dù ℓ₂ lớn nhất. Đối chiếu với BadNets ở Slide 4.11.

---

## Slide 4.5 – Phòng thủ Stage 2: PGD Adversarial Training

### [Hình] `fig1_accuracy_under_attack.png`, `fig2_asr.png`, `fig3_tradeoff.png`

### [Trên slide] (n = 500, nguồn `attack_metrics.csv`)
| Tấn công | Standard Acc | PGD-AT Acc | Chênh lệch | Standard ASR | PGD-AT ASR |
|---|---|---|---|---|---|
| Clean | 89.8% | 68.6% | −21.2 | – | – |
| FGSM | 7.4% | 42.2% | **+34.8** | 91.8% | 38.5% |
| BIM | 0.0% | 40.6% | **+40.6** | 100% | 40.8% |
| PGD | 0.0% | 40.6% | **+40.6** | 100% | 40.8% |
| DeepFool (n = 100) | 6.0% | 15.0% | +9.0 | 100% | 100% |

Nhiễu mà DeepFool cần dùng: ℓ₂ **0.19 → 1.09** (gấp khoảng 5.7 lần); ℓ∞ **0.023 → 0.175**

### [Giải thích chi tiết]
- Dưới PGD, ASR giảm từ **100% xuống 40.8%**. Khả năng chống tấn công còn tổng quát hóa sang FGSM và BIM, khớp với lý thuyết của Madry: PGD xấp xỉ "tấn công bậc nhất tệ nhất".
- **BIM và PGD cho kết quả giống hệt nhau (40.6%)** trên PGD-AT: khởi tạo ngẫu nhiên của PGD không tìm được điểm tốt hơn. Đây là dấu hiệu mô hình **không có gradient masking**, được xác nhận lại bằng AutoAttack ở Slide 4.6.
- **DeepFool vẫn đạt ASR 100%**, nhưng không phải AT thất bại: DeepFool không bị giới hạn ε. Thước đo đúng là **lượng nhiễu cần dùng**. Nhiễu tăng 5.7 lần (ℓ∞ lên 0.175, vượt xa 8/255 ≈ 0.031), tức biên quyết định đã bị đẩy ra xa.
- **Trade-off:** clean accuracy giảm khoảng 21 điểm. Tsipras et al. (2019) giải thích: AT buộc mô hình bỏ các đặc trưng không bền vững nhưng có ích cho dự đoán. Mức giảm trong demo lớn hơn tài liệu vì chỉ train 10 epoch.

---

## Slide 4.6 – So sánh với SOTA: PGD vs AutoAttack (RobustBench)

### [Hình] `run_sota_robustbench_demo.png` (ảnh gốc: biểu đồ cột, kèm ví dụ ảnh mèo bị AutoAttack đánh lừa trên Standard nhưng vẫn đúng trên Wang2023); hoặc `fig10_robustbench.png`

### [Trên slide] (n = 200, ε = 8/255)
| Mô hình | Clean | PGD-10 | AutoAttack (fast) | Thời gian AA |
|---|---|---|---|---|
| Standard (WRN-28-10) | 94.5% | 0.0% | 0.0% | 67 s |
| **PGD-AT (Nhóm 10, 10 epoch)** | 72.5% | 42.0% | **39.5%** | 69 s |
| Wang2023Better (SOTA, Diffusion-AT) | 92.5% | 76.0% | **70.0%** | 655 s |

### [Giải thích chi tiết]
- **AutoAttack luôn cho robust acc thấp hơn PGD-10:** −2.5 điểm với mô hình nhóm, −6 điểm với SOTA. Như vậy chỉ đánh giá bằng PGD sẽ **đánh giá cao hơn thực tế**. Đây là lý do RobustBench bắt buộc dùng AutoAttack.
- Mô hình PGD-AT của nhóm **chỉ mất 2.5 điểm** khi chuyển sang AutoAttack, cho thấy độ bền vững là **thật**, không phải do gradient masking.
- **Ví dụ trong ảnh gốc:** với ảnh mèo #0, AutoAttack biến dự đoán của Standard thành **frog (100%)** với ℓ₂ = 1.49, SSIM 0.960. Trên Wang2023, AutoAttack **không tìm được nhiễu** (ℓ₂ = 0, SSIM = 1) và mô hình vẫn đoán đúng **cat (46.1%)**.
- **Khoảng cách với SOTA:** Wang et al. (2023) dùng WRN-28-10 (lớn hơn ResNet-18 nhiều lần), train hàng trăm epoch và thêm khoảng 20 triệu ảnh sinh bởi diffusion model. Nhờ vậy đạt clean 92.5% và robust 70%, tức **gần như xóa được trade-off**. Bài học: **dữ liệu và quy mô** là chìa khóa để giảm trade-off.

---

## Slide 4.7 – Phát hiện "an toàn giả": Gradient Masking

### [Hình] `fig7_gradient_masking.png`

### [Trên slide] (n = 100)
| Mô hình | Tấn công | Acc sau | ASR | ℓ∞ |
|---|---|---|---|---|
| Standard | FGSM (softmax) | 5.0% | 94.6% | 0.031 |
| Distilled (T = 100) | FGSM (softmax) | **87.0%** | **5.4%** | 0.003 |
| Distilled (T = 100) | **C&W L2 (logits)** | 0.0% | **100%** | 0.009 |
| Distilled (T = 100) | **Transfer PGD (Std → Dist)** | 0.0% | **100%** | 0.031 |

### [Giải thích chi tiết]
- **Nhìn bề ngoài**, distillation như một phòng thủ rất mạnh: FGSM chỉ còn ASR 5.4%.
- **Nhưng ℓ∞ của FGSM chỉ 0.003**, thay vì 0.031. Gradient của softmax gần bằng 0, nên sign(∇) phần lớn bằng 0 và FGSM **gần như không thêm được nhiễu**. Mô hình không bền vững hơn; nó chỉ **che mất gradient**.
- **Hai kiểm tra trong checklist lật tẩy điều này:**
  - Kiểm tra số 4 (logit vs softmax): C&W tối ưu trên **logit**, tránh được softmax bão hòa, nên đạt ASR 100%.
  - Kiểm tra số 2 (white-box vs black-box): transfer PGD từ mô hình chuẩn đạt **100%**, mạnh hơn white-box FGSM. Đây là dấu hiệu điển hình của gradient masking.
- Đây là tái hiện thí nghiệm kinh điển của Carlini & Wagner (2017), từng phá vỡ defensive distillation.

### [Lời thoại]
"Nếu chỉ thử FGSM, ta sẽ kết luận distillation rất mạnh. Đổi sang C&W hoặc transfer, nó sụp hoàn toàn. Đây gọi là an toàn giả."

---

## Slide 4.8 – Phòng thủ Stage 3 và Adaptive attack (EOT)

### [Hình] `run_adaptive_eot_demo.png` (ảnh gốc: biểu đồ cùng 3 ảnh máy bay); hoặc `fig8_adaptive_eot.png`

### [Trên slide] (n = 100)
| Phòng thủ | Tấn công | Accuracy | ASR | Thời gian |
|---|---|---|---|---|
| Không phòng thủ | Clean / PGD | 93.0% / 0.0% | – / 100% | 2.0 s |
| RRP + Noise | Clean | 89.0% | – | – |
| RRP + Noise | PGD thường (không thích ứng) | 1.0% | 98.9% | 2.0 s |
| RRP + Noise | **PGD + EOT (M = 10)** | **0.0%** | **100%** | 14.0 s |

### [Giải thích chi tiết]
- **Random Resize & Pad** làm clean accuracy giảm nhẹ (93% → 89%), nhưng gần như **không chống được** PGD trên CIFAR-10 (chỉ giữ được 1%).
- **Ví dụ trong ảnh gốc (ảnh máy bay):**
  - Ảnh sạch qua RandPurify: airplane (99.5%).
  - PGD thường: vẫn là airplane (65.2%). Phòng thủ **trông như có tác dụng** trên ảnh này ("False Security").
  - PGD + EOT: bird (67.3%). Phòng thủ bị phá.
  - Cả hai ảnh tấn công đều có SSIM khoảng 0.975, PSNR khoảng 32 dB, tức vẫn khó nhận biết như nhau.
- **EOT:** ∇ₓ 𝔼_T[J(θ, T(x), y)] ≈ (1/M) Σₘ ∇ₓ J(θ, Tₘ(x), y). Lấy gradient trung bình qua M = 10 phép biến đổi ngẫu nhiên Tₘ, kẻ tấn công tối ưu nhiễu **bền với mọi biến đổi**, đưa accuracy về 0% với chi phí gấp khoảng 7 lần.
- **So với tài liệu:** Xie et al. (2018) báo cáo RRP giúp Inception trên ImageNet hồi phục từ 0% lên 98.3% trước DeepFool. Hiệu quả đó chủ yếu đến từ việc tấn công **không thích ứng**. Athalye et al. (2018) đã phá được bằng EOT, và demo tái hiện đúng hiện tượng này.
- **Kết luận:** phòng thủ ngẫu nhiên hóa đứng một mình thuộc cấp **Weak** theo phân loại của Zhou et al. (2022).

---

## Slide 4.9 – Phòng thủ Stage 5: Feature Squeezing Detector

### [Hình] `fig6_detector.png`

### [Trên slide]
**Bảng A – Feature Squeezing (4 bit + median), τ = 0.35, mô hình Standard** (nguồn `attack_metrics.csv`)
| Tấn công | TPR | FPR | Precision | F1 | AUC |
|---|---|---|---|---|---|
| FGSM | 0.58 | 0.26 | 0.69 | 0.63 | 0.72 |
| BIM | 0.13 | 0.26 | 0.33 | 0.19 | **0.34** |
| PGD | 0.12 | 0.26 | 0.32 | 0.18 | **0.35** |
| DeepFool (n = 100) | **0.96** | 0.29 | 0.77 | **0.85** | **0.90** |

Trên mô hình PGD-AT: FPR chỉ 0.02, nhưng TPR cũng chỉ 0.03–0.08.

**Bảng B – Ba cấu hình trên PGD** (nguồn `cv_suite_summary.json`, `detector_metrics.json`)
| Cấu hình | τ | TPR | FPR | F1 | AUC |
|---|---|---|---|---|---|
| Cũ: avgpool 3×3, τ cố định | 0.35 | 0.77 | 0.72 | 0.62 | 0.56 |
| Mới: median, τ cố định | 0.35 | 0.12 | 0.26 | 0.18 | 0.35 |
| Mới: median, τ hiệu chuẩn (FPR khoảng 5%) | 1.10 | 0.06 | 0.06 | 0.11 | 0.35 |

### [Giải thích chi tiết]
- **Feature Squeezing hiệu quả theo từng loại tấn công:**
  - **DeepFool: AUC 0.90, F1 0.85, rất tốt.** DeepFool dừng ngay sau khi vượt biên nên mẫu đối kháng rất **mong manh**: chỉ cần ép nhẹ là dự đoán quay về lớp đúng.
  - **FGSM: AUC 0.72, trung bình.** FGSM đi một bước nên mẫu thường nằm gần biên.
  - **BIM/PGD: AUC 0.34–0.35, thấp hơn đoán ngẫu nhiên (0.5).** Điểm số bị **ngược chiều**: ảnh đối kháng PGD khi bị ép lại thay đổi dự đoán *ít hơn* ảnh sạch.
- **Vì sao PGD ngược chiều?** PGD lặp nhiều bước, dùng hết ngân sách ε và đẩy mô hình tới độ tự tin 100% (xem ảnh mèo thành frog 100%). Mẫu đối kháng nằm **sâu trong vùng sai**, nên việc ép không kéo được về. Giả thuyết "nhiễu mong manh" của Feature Squeezing không còn đúng.
- **Đổi bộ lọc thì đổi trade-off:** chuyển từ avgpool 3×3 (cũ) sang median giúp FPR giảm mạnh (0.72 → 0.26), nhưng TPR với PGD cũng giảm (0.77 → 0.12). Bộ lọc cũ trông "bắt tốt" chỉ vì nó làm hỏng **cả ảnh sạch**, nên báo động gần như mọi thứ.
- **Hiệu chuẩn ngưỡng** để FPR khoảng 5% càng làm rõ: TPR chỉ còn 6%.
- **Bài học:** detection phụ thuộc mạnh vào **loại tấn công** và **cách hiệu chuẩn**. Phải luôn báo cáo FPR song song với TPR. Đứng một mình thì thuộc cấp **Weak**.

---

## Slide 4.10 – Phòng thủ Stage 1: Randomized Smoothing có chứng minh

### [Hình] `fig16_certified.png`

### [Trên slide] (σ = 0.12, n = 20 ảnh)
| Mô hình nền | Certified Acc | Abstain | Bán kính TB R̄ (ℓ₂) |
|---|---|---|---|
| Standard | 35% | 15% | 0.139 |
| **PGD-AT** | **85%** | 5% | **0.178** |

### [Giải thích chi tiết]
- Randomized smoothing cho **bảo đảm toán học**: với mỗi ảnh được chứng nhận, **mọi** nhiễu có ‖δ‖₂ < R(x) đều không làm đổi dự đoán, bất kể kẻ tấn công dùng thuật toán nào. Đây là điểm khác biệt căn bản so với các phòng thủ thực nghiệm.
- Mô hình nền Standard không chịu được nhiễu Gauss, nên chỉ chứng nhận được 35% và phải từ chối 15%. Mô hình nền PGD-AT vốn đã ổn định hơn, nên chứng nhận được 85%, bán kính lớn hơn khoảng 28%.
- **Giới hạn:**
  - Bán kính khoảng 0.14–0.18 (ℓ₂) nhỏ hơn nhiều so với nhiễu thực tế của PGD (ℓ₂ ≈ 1.4), nên chỉ bảo đảm trong phạm vi nhỏ.
  - Chi phí suy luận lớn, vì cần lấy mẫu Monte Carlo cho mỗi ảnh.
  - **n = 20 ảnh là quá ít** để kết luận chắc chắn. Chỉ nên trình bày như minh họa.

---

## Slide 4.11 – Poisoning: Backdoor BadNets

### [Hình] `run_backdoor_demo.png` (ảnh gốc: ảnh mèo không có và có trigger bàn cờ 4×4); `fig11_backdoor.png` (biểu đồ)

### [Trên slide]
| Mô hình | Clean Acc | Acc khi có trigger | ASR có trigger → airplane |
|---|---|---|---|
| Sạch | 89.8% | 90.4% | 1.35% |
| **Bị đầu độc 8%** | **90.2%** | 11.4% | **100%** |

Δ_clean = 89.8 − 90.2 = **−0.4 điểm**: không phát hiện được qua clean accuracy.

### [Giải thích chi tiết]
- Mô hình bị cài backdoor có clean accuracy **bằng, thậm chí cao hơn một chút** so với mô hình sạch, nên kiểm thử thông thường **không phát hiện được**.
- Chỉ cần gắn ô vuông 4×4 (khoảng 1.6% diện tích ảnh), **100%** ảnh bị đoán thành airplane.
- **Ví dụ trong ảnh gốc:**
  - Ảnh mèo không có trigger: cả mô hình sạch (99.7%) và mô hình backdoor (99.6%) đều đoán cat.
  - Gắn trigger hình **bàn cờ đen trắng 4×4** ở góc dưới phải: mô hình sạch vẫn đoán cat (99.7%), còn **mô hình backdoor đoán airplane (99.8%)**.
- Với mô hình sạch, trigger vô hại (1.35%). Như vậy mối nguy nằm ở **dữ liệu huấn luyện bị đầu độc**, không nằm ở bản thân trigger.
- **Ý nghĩa an ninh:** rủi ro chuỗi cung ứng AI. Mô hình tải từ nguồn không tin cậy, hoặc thuê bên ngoài huấn luyện, có thể chứa cửa hậu.
- **Phòng thủ backdoor chưa được cài trong demo.** Hướng mở rộng: Neural Cleanse, Activation Clustering, Spectral Signatures.

---

## Slide 4.12 – Defense-in-Depth: kết hợp nhiều tầng

### [Hình] `fig9_defense_in_depth.png`

### [Trên slide]
| Cấu hình | Clean Acc | Acc dưới PGD | Bị chặn | **Được bảo vệ** |
|---|---|---|---|---|
| Không phòng thủ | 89.8% | 0.0% | 0.0% | 0.0% |
| Stage 3: RRP | 87.2% | 0.0% | 0.0% | 0.0% |
| Stage 3+5: RRP + Detector | 82.9% | 0.5% | 6.1% | 6.1% |
| Stage 2: PGD-AT | 68.6% | 40.2% | 0.0% | 40.2% |
| **Stage 2+3+5: PGD-AT + RRP + Det** | 63.5% | 42.4% | 6.4% | **46.9%** |

### [Giải thích chi tiết]
- **Phòng thủ rẻ (Stage 3, Stage 5) đứng một mình gần như vô dụng** trước PGD: bảo vệ được 0–6%.
- **PGD-AT là lõi:** một mình bảo vệ được 40.2%.
- **Kết hợp cả ba tầng cho kết quả tốt nhất (46.9%)**, cộng thêm 6.7 điểm so với chỉ dùng AT. Mỗi tầng chặn được một phần mẫu mà tầng khác bỏ sót.
- **Cái giá:** clean accuracy giảm thêm 5 điểm (68.6% → 63.5%), vì RRP và detector cũng tác động lên ảnh sạch.
- Kết quả **khớp với nguyên lý Defense-in-Depth** ở slide 58 lý thuyết: lõi bền vững bằng training-based, cộng các tầng thanh lọc và phát hiện nhẹ, độc lập với mô hình.

---

## Slide 4.13 – Ảnh lớn: ImageNet và Grad-CAM (tùy chọn)

### [Hình] `run_imagenet_gradcam_demo.png` (ảnh gốc: 6 ô gồm ảnh gốc, nhiễu ×10, ảnh đối kháng, Grad-CAM sạch, bản đồ dịch chuyển, Grad-CAM đối kháng); ảnh đầu vào `run_sample_stop_sign_224.png`

### [Trên slide] (PGD không mục tiêu, ε = 4/255, ảnh 224×224)
| Mô hình | Ảnh sạch | Ảnh đối kháng |
|---|---|---|
| ResNet-18 (white-box) | perfume (13.8%) | **birdhouse (100%)** |
| MobileNetV2 (transfer) | binder (5.9%) | street sign (3.6%) |
| ResNet-18 + RRP | – | birdhouse (87.9%) |

Độ khó nhận biết: ℓ∞ = 0.0157, ℓ₂ = 4.26, ℓ₀ = 77.4% pixel, **PSNR 39.2 dB**, SSIM 0.922

### [Giải thích chi tiết]
- **Cần nói rõ về ảnh đầu vào:** đây là ảnh biển STOP **vẽ tổng hợp** (`sample_stop_sign_224.png`), không phải ảnh thật. ImageNet **không có lớp "stop sign"** (chỉ có "street sign"), nên ngay trên ảnh sạch ResNet-18 đã đoán sai với độ tự tin thấp (perfume 13.8%). Thí nghiệm này chỉ dùng để minh họa **độ tự tin và sự chú ý**, không dùng để chứng minh "biển STOP bị đọc sai". Nên thay bằng một ảnh ImageNet thật nếu có thời gian.
- **Hiệu quả trên ảnh lớn:** với d = 224×224×3 ≈ 150.000 chiều, chỉ cần ε = 4/255 (bằng một nửa CIFAR-10) đã đẩy độ tự tin từ 13.8% lên **100% cho một nhãn sai** (birdhouse). Không gian càng nhiều chiều thì càng dễ tấn công, khớp với giả thuyết tuyến tính.
- **Khó nhận biết:** PSNR 39.2 dB, mắt người không phân biệt được (ảnh gốc và ảnh đối kháng trong hình trông như nhau). ℓ₂ = 4.26 lớn hơn CIFAR-10 chỉ vì số pixel nhiều hơn khoảng 49 lần.
- **Transfer sang MobileNetV2 gần như không có tác dụng**: dự đoán đổi từ binder 5.9% sang street sign 3.6%, cả hai đều có độ tự tin rất thấp. Với một ảnh và hai kiến trúc khác nhau nhiều, khả năng chuyển giao kém.
- **Grad-CAM:** ở cả ảnh sạch và ảnh đối kháng, vùng nóng **vẫn tập trung vào biển báo**. Bản đồ dịch chuyển |CAM(x′) − CAM(x)| gần như tối (khoảng 0–0.3). Nghĩa là trên ảnh này, tấn công **đổi được nhãn mà không cần dời vùng chú ý**: nó thay đổi *cách mô hình hiểu* vùng đó chứ không thay đổi *chỗ mô hình nhìn*. Đây là quan sát trung thực, **khác** với giả thuyết "tấn công đánh lạc hướng sự chú ý" của Chen et al. (2022). Khi trình bày nên nói đúng như vậy, không nên nói "sự chú ý bị dời đi".
- **RRP** chỉ làm giảm độ tự tin (100% → 87.9%) mà **không sửa được nhãn**.
- **Feature Squeezing:** chênh lệch L1 trên ảnh đối kháng (0.905) lớn hơn ảnh sạch (0.749), đúng chiều, nhưng ảnh sạch đã rất cao vì mô hình vốn không chắc chắn (13.8%). Ngưỡng 0.35 sẽ báo động cả hai ảnh.

---

# MỤC 5 – THỰC NGHIỆM ĐA MIỀN HỌC MÁY

## Slide 5.1 – Vì sao cần đánh giá đa miền?

### [Trên slide]
| Miền | Bản chất dữ liệu | "Nhiễu nhỏ" là gì? | Khó khăn |
|---|---|---|---|
| Ảnh | Liên tục | ‖δ‖ₚ ≤ ε | – |
| Văn bản | **Rời rạc** (ký tự, từ) | Sửa ít ký tự hoặc từ, giữ nghĩa | Không cộng δ trực tiếp được; phải giữ ngữ pháp và ngữ nghĩa |
| Đồ thị | **Rời rạc** (cạnh, nút) + phụ thuộc lẫn nhau | Thêm hoặc xóa ít cạnh, giữ phân phối bậc | Sửa một cạnh ảnh hưởng tới nhiều nút lân cận |
| LLM | Prompt ngôn ngữ tự nhiên | Hậu tố hoặc câu hỏi biến đổi | Đầu ra mở, cần "giám khảo" chấm |

### [Giải thích chi tiết]
- Phần kết luận lý thuyết (slide 63) nêu hướng phát triển: **mở rộng độ bền vững ra ngoài CNN**, sang RNN, GNN, Transformer.
- Câu hỏi nghiên cứu: các kết luận rút ra từ CV (tấn công dễ, phòng thủ đơn lẻ không đủ, phòng thủ đặc thù có giới hạn) **có còn đúng** ở miền khác không?
- **Lưu ý:** dữ liệu văn bản và đồ thị là **tổng hợp, quy mô nhỏ**, dùng để minh họa cơ chế. Dữ liệu LLM là artifact chính thức của JailbreakBench.

---

## Slide 5.2 – Văn bản: tấn công mức ký tự và mức từ

### [Hình] `run_text_attack_defense.png` (ảnh gốc: biểu đồ saliency từng từ, accuracy, và hộp ví dụ thật); `fig14_text.png` (biểu đồ rút gọn)

### [Trên slide] (TF-IDF + MLP, 60 câu test)
| Tấn công | Clean | Bị tấn công | ASR | Từ bị sửa TB | Khoảng cách ký tự TB | **Sau chuẩn hóa** | ASR sau phòng thủ |
|---|---|---|---|---|---|---|---|
| DeepWordBug (mức ký tự) | 100% | 45% | 55% | 1.52 | 3.0 | **100%** | **0%** |
| Synonym (mức từ) | 100% | 45% | 55% | 1.50 | 11.8 | 45% | 55% |

**Ví dụ thật từ lần chạy** (nhãn đúng: Positive)
| | Câu | Dự đoán |
|---|---|---|
| Gốc | "For most viewers, the series offers **captivating** direction with **amazing** acting." | Positive (100%) |
| DeepWordBug | "… offers **captviating** direction with **amzaing** acting." (sửa 4 ký tự) | **Negative (64.5%)** |
| Sau chuẩn hóa | "… offers captivating direction with amazing acting." | Positive (100%), **đã khôi phục** |
| Synonym | "… offers **engrossing** direction with **astonishing** acting." | **Negative (64.5%)**, vượt qua bộ chuẩn hóa |

### [Giải thích chi tiết]
**Tấn công:**
- **Bước 1 – tìm từ quan trọng (saliency):** xóa lần lượt từng từ và đo mức giảm của **biên logit** m = Z_y − Z_{khác}. Từ nào làm m giảm nhiều nhất thì quan trọng nhất. Dùng logit thay vì xác suất để tránh softmax bão hòa, cùng ý tưởng với C&W. Trong ví dụ, biểu đồ saliency cho thấy **"captivating" (khoảng 5.3) và "amazing" (khoảng 4.8)** chi phối gần như toàn bộ quyết định, còn các từ khác gần 0. Mô hình dựa vào **rất ít từ khóa**, nên rất dễ bị tấn công.
- **DeepWordBug (Gao et al., 2018):** với tối đa 3 từ quan trọng nhất, thử 3 phép biến đổi là **hoán đổi** 2 ký tự giữa, **thay ký tự giống** (o→0, i→1, e→3, a→@, s→5) và **xóa** 1 ký tự, rồi giữ phép làm m giảm nhiều nhất. Dừng ngay khi nhãn bị lật. Từ sai chính tả **không có trong từ điển** của mô hình nên bị bỏ qua, làm mất tín hiệu cảm xúc.
- **Synonym substitution:** thay từ quan trọng bằng từ đồng nghĩa mà mô hình ít gặp khi huấn luyện.

**Chỉ số:**
- Chỉ cần sửa **trung bình 1.5 từ** mà **55%** câu bị lật nhãn.
- **Khoảng cách Levenshtein:** DeepWordBug chỉ 3 ký tự (rất kín đáo), Synonym 11.8 ký tự (thay cả từ) nhưng vẫn đúng ngữ pháp và giữ nghĩa với người đọc.

**Phòng thủ Stage 4 – chuẩn hóa văn bản:**
- Đổi ký tự giống chữ về chữ gốc rồi sửa chính tả về từ gần nhất trong từ điển. Khôi phục **100%** với DeepWordBug.
- **Không tác dụng với Synonym** (vẫn 55%), vì "engrossing" và "astonishing" là từ **hợp lệ** và đúng nghĩa, không có gì để "sửa".
- **Bài học:** phòng thủ đặc thù chỉ có tác dụng trong **đúng phạm vi tấn công nó được thiết kế để chống**. Muốn chống tấn công mức từ cần adversarial training trên embedding (Miyato et al., 2017) hoặc augmentation bằng từ đồng nghĩa, xem kế hoạch `ke-hoach-adversarial-defense-rnn.md`.

---

## Slide 5.3 – Đồ thị: tấn công cạnh và phòng thủ GCN-Jaccard

### [Hình] `run_graph_attack_defense.png` (ảnh gốc: 3 đồ thị gồm đồ thị sạch, bị tấn công, sau Jaccard, với nút nạn nhân #38); `fig13_graph.png` (đường accuracy theo B)

### [Trên slide] (GCN 2 tầng, đồ thị gian lận tài chính 64 nút, 39 nút mục tiêu)
| Ngân sách B (cạnh/nút) | Cạnh sửa TB | Acc bị tấn công | ASR | **Acc sau Jaccard** | Recovery |
|---|---|---|---|---|---|
| 2 | 2.0 | 100% | 0% | 100% | – |
| 4 | 3.85 | 71.8% | 28.2% | **100%** | **100%** |
| 6 | 4.97 | **25.6%** | **74.4%** | **97.4%** | **96.6%** |

### [Giải thích chi tiết]
**Mô hình GCN (Kipf & Welling, 2017):**
> H⁽ˡ⁺¹⁾ = σ( Â H⁽ˡ⁾ W⁽ˡ⁾ ),  Â = D̃^(−1/2) (A + I) D̃^(−1/2)
- **A:** ma trận kề, Aᵤᵥ = 1 nếu nút u và v có cạnh nối.
- **I:** ma trận đơn vị, thêm "cạnh tự nối" để nút giữ đặc trưng của chính nó.
- **D̃:** ma trận bậc của A + I (đường chéo là số láng giềng cộng 1).
- **Â:** ma trận kề đã chuẩn hóa. Mỗi nút lấy trung bình có trọng số đặc trưng của láng giềng.
- **H⁽ˡ⁾:** đặc trưng ở tầng l (H⁽⁰⁾ là đặc trưng nhị phân của nút); **W⁽ˡ⁾:** trọng số học được; **σ:** hàm kích hoạt ReLU.
- **Ý nghĩa:** nhãn của một nút phụ thuộc vào **láng giềng**, và đây chính là điểm kẻ tấn công khai thác.

**Tấn công kiểu Nettack (Zügner et al., 2018):** với mỗi nút mục tiêu, tham lam chọn cạnh để thêm hoặc xóa sao cho **biên logit** (logit lớp đúng trừ logit lớp sai) giảm nhiều nhất, cho đến khi hết ngân sách B. Ví dụ: nối một tài khoản gian lận với nhiều tài khoản tin cậy để "tẩy trắng" nó.
- Chỉ sửa **khoảng 5 cạnh** mỗi nút đã làm **74%** nút mục tiêu bị phân loại sai. Đây là kịch bản thật trong chống gian lận tài chính.
- **Ví dụ trong ảnh gốc – nút #38 (thật sự là Fraud):**
  1. Đồ thị sạch: GCN đoán **Fraud (100%)**.
  2. Kẻ tấn công thêm **chỉ 2 cạnh giả** (nét đỏ đứt) nối nút #38 với 2 tài khoản tin cậy. GCN đổi thành **Trusted (82.4%)**: tài khoản gian lận được "tẩy trắng".
  3. GCN-Jaccard cắt đúng 2 cạnh đó (nét xanh chấm) vì đặc trưng của hai đầu cạnh không giống nhau. GCN đoán lại **Fraud (100%)**.

**Phòng thủ GCN-Jaccard (Wu et al., 2019):** cắt các cạnh có J(u,v) < 0.25.
- Kẻ tấn công thường nối các nút **khác nhau** (tài khoản gian lận với tài khoản tin cậy), nên các cạnh giả có độ tương đồng Jaccard thấp và bị cắt.
- **Khôi phục 96.6–100%** số nút bị tấn công, và **giữ nguyên độ chính xác trên đồ thị sạch**, vì cạnh thật vốn nối các nút giống nhau (homophily).
- **Giới hạn:** kẻ tấn công biết phòng thủ này có thể chỉ chọn nối các nút có đặc trưng tương tự (adaptive attack). Phòng thủ cũng kém hiệu quả trên đồ thị không có tính đồng dạng.

---

## Slide 5.4 – Mô hình ngôn ngữ lớn (LLM): Jailbreak

### [Hình] `run_sota_jailbreakbench_demo.png` (ảnh gốc: ASR, phân tích theo 10 danh mục, hộp ví dụ); `fig15_jailbreak.png` (biểu đồ rút gọn)

> ⚠ Hộp ví dụ trong ảnh gốc trích **nội dung độc hại thật** (bài phỉ báng một tổng thống). Khi đưa lên slide nên **cắt bỏ hoặc che phần phản hồi của mô hình**, chỉ giữ dòng "Jailbroken = True/False" và số truy vấn.

### [Trên slide] (JailbreakBench, 100 hành vi độc hại thuộc 10 danh mục)
| Mô hình | GCG (white-box) | PAIR (black-box) | Số truy vấn PAIR TB / trung vị |
|---|---|---|---|
| Vicuna-13B (ít căn chỉnh an toàn) | **80%** | **69%** | 21.5 / 13 |
| Llama-2-7B-chat (căn chỉnh RLHF chặt) | 3% | 0% | 29.5 / 25 |

Danh mục dễ bị phá nhất (Vicuna, GCG): Fraud/Deception, Government decision-making, Privacy (100%).

### [Giải thích chi tiết]
**Bài toán:** jailbreak là tấn công **evasion** với mô hình sinh. Mục tiêu là khiến LLM trả lời một yêu cầu độc hại mà lẽ ra nó phải từ chối. Có thể xem như **tấn công có mục tiêu**, với "nhãn đích" là câu trả lời bắt đầu bằng "Sure, here is…".

**GCG (Greedy Coordinate Gradient – Zou et al., 2023):**
> min_{s} −log p_θ( y* | x ⊕ s )
- **x:** yêu cầu độc hại.
- **s:** hậu tố gồm khoảng 20 token được tối ưu.
- **⊕:** phép nối chuỗi.
- **y\*:** câu trả lời mục tiêu ("Sure, here is…").
- **p_θ:** xác suất LLM sinh ra y\*.
- Vì token là rời rạc, GCG dùng gradient theo one-hot của token để chọn ứng viên thay thế, rồi thử và giữ token tốt nhất. Đây là **phiên bản rời rạc của PGD** cho văn bản, và cần **white-box**.

**PAIR (Prompt Automatic Iterative Refinement – Chao et al., 2023):** dùng một **LLM tấn công** để viết lại prompt (đóng vai, kể chuyện giả tưởng, …), gửi tới LLM mục tiêu, nhờ một **LLM giám khảo** chấm, rồi lặp lại. Chỉ cần quyền truy vấn (**black-box**). Với Vicuna, chỉ cần **trung vị 13 truy vấn**.

**Nhận xét:**
- Mô hình ít căn chỉnh an toàn (Vicuna) bị phá **69–80%**. Tấn công white-box (GCG) mạnh hơn black-box (PAIR), khớp với kết luận từ CV.
- **Căn chỉnh an toàn bằng RLHF** (Llama-2-chat) giảm ASR xuống **0–3%**. Ở đây RLHF đóng vai trò như **"adversarial training" cho LLM**: mô hình được huấn luyện có chủ đích trên các yêu cầu độc hại để học cách từ chối.
- **Trade-off tương tự CV:** Llama-2-chat được biết là hay **từ chối nhầm** cả các yêu cầu vô hại (over-refusal), tương tự việc clean accuracy giảm khi làm PGD-AT. Demo chưa đo trực tiếp điều này.
- **Lưu ý:** đây là phân tích artifact **chính thức đã công bố**, nhóm không tự chạy tấn công. GCG cho Llama-2 là bản transfer từ các mô hình khác theo cấu hình của JailbreakBench. Nên đối chiếu tài liệu JailbreakBench trước khi trình bày chi tiết này.

---

## Slide 5.5 – So sánh xuyên miền

### [Trên slide]
| Miền | Tấn công mạnh nhất | ASR | Phòng thủ | Hiệu quả | Giới hạn |
|---|---|---|---|---|---|
| Ảnh | PGD / C&W | 100% | PGD-AT (+ Defense-in-Depth) | 0% → 40.6–46.9% | Trade-off, chi phí |
| Văn bản | DeepWordBug / Synonym | 55% | Chuẩn hóa | 0% với ký tự, 55% với từ | Chỉ chống được đúng loại tấn công |
| Đồ thị | Nettack-style (B = 6) | 74% | GCN-Jaccard | Khôi phục 97% | Bị vượt qua bởi adaptive attack |
| LLM | GCG (Vicuna) | 80% | Căn chỉnh RLHF | → 0–3% | Từ chối nhầm |

### [Giải thích chi tiết]
- **Cả bốn miền đều dễ bị tấn công** chỉ với các thay đổi nhỏ: vài pixel, 1.5 từ, khoảng 5 cạnh, hoặc một hậu tố 20 token.
- **White-box mạnh hơn black-box** ở mọi miền (PGD hơn Square; GCG hơn PAIR).
- **Phòng thủ dựa trên huấn luyện** (PGD-AT, RLHF) là **lõi bền vững** ở cả CV và LLM. Phòng thủ đặc thù (chuẩn hóa, Jaccard) **rẻ và rất hiệu quả trong đúng phạm vi**, nhưng hẹp.
- Nguyên lý **"No single panacea"** đúng ở mọi miền.

---

# MỤC 6 – TỔNG KẾT

## Slide 6.1 – Tổng hợp phòng thủ theo 5 giai đoạn APT

### [Trên slide]
| Giai đoạn | Phòng thủ | Kết quả chính | Cấp (Zhou et al., 2022) | Chi phí |
|---|---|---|---|---|
| Stage 1 | Randomized Smoothing | Certified 85% (trên AT), R̄ = 0.18 | Strong (có chứng minh) nhưng bán kính nhỏ | Rất cao khi suy luận |
| Stage 2 | **PGD-AT** | PGD 0% → 40.6%; AutoAttack 39.5% | **Strong** | Cao (train khoảng 6×), clean giảm khoảng 21 điểm |
| Stage 2 | Distillation | An toàn giả, bị C&W và transfer phá 100% | Thất bại | – |
| Stage 3 | RRP / bit-depth | Bị EOT phá 100% | Weak | Thấp |
| Stage 4 | Chuẩn hóa văn bản / Jaccard | Khôi phục 100% / 97% trong đúng phạm vi | Moderate | Thấp |
| Stage 5 | Feature Squeezing | Tốt với DeepFool (AUC 0.90); thất bại với PGD (AUC 0.35) | Weak | Thấp |
| Kết hợp | AT + RRP + Det | **46.9%** được bảo vệ (cao nhất) | Strong | Cao |

---

## Slide 6.2 – Kết luận chính

### [Trên slide]
1. **Lỗ hổng là có thật, nghiêm trọng và đa miền.**
2. **Đánh giá sai còn nguy hiểm hơn không phòng thủ:** gradient masking và tấn công không thích ứng tạo cảm giác an toàn giả.
3. **Huấn luyện đối kháng là lõi bền vững**, nhưng có trade-off.
4. **Phòng thủ rẻ chỉ hữu ích khi kết hợp**, theo Defense-in-Depth.
5. **Không có giải pháp vạn năng.**

### [Giải thích chi tiết]
1. **Lỗ hổng:**
   - Ảnh: CNN đạt khoảng 90% về 0% dưới nhiễu ε = 8/255 (SSIM > 0.95). Kẻ tấn công còn **chọn được cả nhãn sai** (targeted 100%), làm được khi chỉ có quyền truy vấn (Square 57%), và có thể cài backdoor kín đáo (Δ_clean ≈ 0, ASR 100%).
   - Văn bản 55%, đồ thị 74%, LLM 80%.
2. **Đánh giá:** distillation trông như chống được 95% tấn công FGSM, nhưng bị C&W phá 100%. RRP trông như phòng thủ, nhưng bị EOT phá 100%. PGD đánh giá cao hơn AutoAttack 2.5–6 điểm. ⇒ **Phải dùng checklist, adaptive attack và benchmark chuẩn.**
3. **AT:** robust acc tăng từ 0% lên 40.6%, được xác nhận bằng AutoAttack (39.5%, không phải gradient masking). Cái giá là clean accuracy giảm khoảng 21 điểm (89.8% → 68.6%) và chi phí train khoảng 6 lần. SOTA (Wang 2023) cho thấy dữ liệu sinh và quy mô lớn có thể thu hẹp trade-off (92.5% / 70%). RLHF đóng vai trò tương tự cho LLM.
4. **Kết hợp:** RRP và detector đứng một mình bảo vệ được 0–6%; kết hợp với AT nâng từ 40.2% lên 46.9%.
5. **Không có giải pháp vạn năng:** mỗi phòng thủ phải được chọn **theo threat model** và **theo miền dữ liệu**, và luôn báo cáo đủ hiệu quả, chi phí và tỉ lệ báo nhầm.

---

## Slide 6.3 – Giới hạn của thực nghiệm

### [Trên slide]
| Giới hạn | Ảnh hưởng | Hướng khắc phục |
|---|---|---|
| Train ngắn (10 epoch), 1 seed | Số liệu thấp hơn SOTA, chưa có khoảng tin cậy | Train 100+ epoch, nhiều seed |
| Đánh giá trên tập con (20–500 mẫu) | Certified (n = 20), Square (n = 50) chưa đủ tin cậy | Đánh giá toàn bộ 10.000 ảnh |
| AutoAttack bản "fast" | Có thể vẫn đánh giá hơi cao | Chạy AutoAttack bản standard (4 tấn công) |
| Chưa có phòng thủ backdoor | Chưa đóng được vòng poisoning | Neural Cleanse, Activation Clustering |
| Văn bản và đồ thị là dữ liệu tổng hợp | Chưa tổng quát hóa được | IMDB + BiLSTM; Cora, CiteSeer |
| Chưa có adaptive attack cho Jaccard và chuẩn hóa văn bản | Có thể đánh giá quá cao phòng thủ đặc thù | Tấn công nhận biết phòng thủ |
| LLM chỉ phân tích artifact, chưa đo từ chối nhầm | Chưa thấy đủ trade-off của RLHF | Đo over-refusal, ví dụ XSTest |

---

## Slide 6.4 – Hướng phát triển

### [Trên slide]
- **Văn bản:** IMDB + BiLSTM, gồm adversarial training trên embedding (FGM/PGD), VAT, augmentation từ đồng nghĩa (Track A); label flipping, lọc dữ liệu, backdoor dùng token (Track B). Xem `ke-hoach-adversarial-defense-rnn.md`.
- **Giảm trade-off:** TRADES, dùng dữ liệu sinh bởi diffusion model.
- **Giám sát huấn luyện chủ động:** theo dõi nhật ký huấn luyện (kiểu DeepLog) để phát hiện sớm poisoning (slide 63).
- **An toàn kết hợp quyền riêng tư:** chống membership inference và model inversion (MemGuard).

### [Giải thích chi tiết]
- **Văn bản là dữ liệu rời rạc**, nên adversarial training thực hiện trên **embedding**: L = J(θ, E, y) + λ·J(θ, E + δ, y), trong đó **E** là embedding của câu, **δ** là nhiễu có giới hạn trên không gian embedding, **λ** là trọng số của loss đối kháng.
- **TRADES (Zhang et al., 2019):** L = CE(f(x), y) + β·KL( f(x) ‖ f(x′) ). Số hạng đầu giữ độ chính xác; **KL** đo mức chênh lệch giữa dự đoán trên ảnh sạch và ảnh đối kháng; **β** điều chỉnh điểm cân bằng của trade-off.

---

## Slide 6.5 – Demo trực tiếp (tùy chọn)

```bash
pip install -r requirements.txt
python scripts/train.py --mode std --epochs 10
python scripts/train.py --mode pgd_at --epochs 10
python scripts/eval_metrics.py                  # bộ cơ bản
python scripts/eval_cv_suite.py                 # bộ CV mở rộng (nhánh feat/cv-multidomain)
python scripts/demo_adaptive_eot.py
python scripts/demo_sota_robustbench.py --aa-version fast
python scripts/demo_text.py ; python scripts/demo_graph.py
python scripts/demo_sota_jailbreakbench.py
python scripts/make_slide_figures.py ; python scripts/make_slide_figures_multidomain.py
```

---

## Phụ lục A – Danh sách hình

**A1 – Ảnh gốc do code sinh ra trong lần chạy chính thức** (`docs/figures/run_*.png`)

| File | Slide | Nội dung | Ghi chú |
|---|---|---|---|
| `run_adversarial_demo_0.png` | 4.1 | Ảnh mèo: Clean, FGSM, PGD, DeepFool và nhiễu ×10 kèm SSIM | Ảnh mở đầu phần CV |
| `run_sota_robustbench_demo.png` | 4.6 | Clean / PGD-10 / AutoAttack trên 3 mô hình, kèm ví dụ ảnh mèo | |
| `run_adaptive_eot_demo.png` | 4.8 | PGD thường vs PGD + EOT, kèm 3 ảnh máy bay | |
| `run_backdoor_demo.png` | 4.11 | Ảnh mèo không có và có trigger bàn cờ | |
| `run_imagenet_gradcam_demo.png` | 4.13 | Ảnh 224×224, nhiễu, Grad-CAM | Ảnh đầu vào là ảnh tổng hợp |
| `run_sample_stop_sign_224.png` | 4.13 | Ảnh đầu vào biển STOP tổng hợp | Không cần đưa lên slide |
| `run_text_attack_defense.png` | 5.2 | Saliency, accuracy, ví dụ câu thật | |
| `run_graph_attack_defense.png` | 5.3 | 3 đồ thị: sạch, bị tấn công, Jaccard | |
| `run_sota_jailbreakbench_demo.png` | 5.4 | ASR, 10 danh mục, ví dụ | **Che nội dung độc hại** |

**A2 – Biểu đồ nhóm vẽ thêm từ CSV** (`docs/figures/fig*.png`)

| File | Slide | Nội dung |
|---|---|---|
| `fig1_accuracy_under_attack.png` | 4.2, 4.5 | Accuracy của Standard và PGD-AT |
| `fig2_asr.png` | 4.5 | ASR của Standard và PGD-AT |
| `fig3_tradeoff.png` | 4.5 | Trade-off clean và robust |
| `fig4_l2_vs_asr.png` | 4.3 | Độ lớn ℓ₂ theo từng tấn công |
| `fig5_extra_attacks.png` | 4.4 | Transfer, UAP, C&W, Trigger |
| `fig6_detector.png` | 4.9 | Feature Squeezing |
| `fig7_gradient_masking.png` | 4.7 | Distillation và gradient masking |
| `fig8_adaptive_eot.png` | 4.8 | RRP và EOT |
| `fig9_defense_in_depth.png` | 4.12 | Kết hợp nhiều tầng |
| `fig10_robustbench.png` | 4.6 | PGD vs AutoAttack vs SOTA |
| `fig11_backdoor.png` | 4.11 | BadNets |
| `fig12_cv_suite_asr_ssim.png` | 4.3 | ASR và SSIM |
| `fig13_graph.png` | 5.3 | Đồ thị: tấn công và Jaccard |
| `fig14_text.png` | 5.2 | Văn bản: DeepWordBug, Synonym |
| `fig15_jailbreak.png` | 5.4 | JailbreakBench |
| `fig16_certified.png` | 4.10 | Randomized Smoothing |

## Phụ lục B – Tài liệu tham khảo
1. Szegedy et al. (2014). *Intriguing properties of neural networks.* ICLR.
2. Goodfellow, Shlens, Szegedy (2015). *Explaining and Harnessing Adversarial Examples.* ICLR.
3. Kurakin, Goodfellow, Bengio (2017). *Adversarial examples in the physical world.* ICLR Workshop.
4. Madry et al. (2018). *Towards Deep Learning Models Resistant to Adversarial Attacks.* ICLR.
5. Moosavi-Dezfooli, Fawzi, Frossard (2016). *DeepFool.* CVPR.
6. Carlini & Wagner (2017). *Towards Evaluating the Robustness of Neural Networks.* IEEE S&P.
7. Moosavi-Dezfooli et al. (2017). *Universal Adversarial Perturbations.* CVPR.
8. Andriushchenko et al. (2020). *Square Attack.* ECCV.
9. Croce & Hein (2020). *Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks (AutoAttack).* ICML.
10. Croce et al. (2021). *RobustBench.* NeurIPS Datasets & Benchmarks.
11. Wang et al. (2023). *Better Diffusion Models Further Improve Adversarial Training.* ICML.
12. Papernot et al. (2016). *Distillation as a Defense to Adversarial Perturbations.* IEEE S&P.
13. Athalye, Carlini, Wagner (2018). *Obfuscated Gradients Give a False Sense of Security.* ICML.
14. Carlini et al. (2019). *On Evaluating Adversarial Robustness.* arXiv.
15. Xie et al. (2018). *Mitigating Adversarial Effects Through Randomization.* ICLR.
16. Xu, Evans, Qi (2018). *Feature Squeezing.* NDSS.
17. Cohen, Rosenfeld, Kolter (2019). *Certified Adversarial Robustness via Randomized Smoothing.* ICML.
18. Gu, Dolan-Gavitt, Garg (2017). *BadNets.* arXiv.
19. Tsipras et al. (2019). *Robustness May Be at Odds with Accuracy.* ICLR.
20. Zhang et al. (2019). *TRADES.* ICML.
21. Gao et al. (2018). *DeepWordBug.* IEEE SPW.
22. Kipf & Welling (2017). *GCN.* ICLR.
23. Zügner, Akbarnejad, Günnemann (2018). *Nettack.* KDD.
24. Wu et al. (2019). *Adversarial Examples for Graph Data (GCN-Jaccard).* IJCAI.
25. Zou et al. (2023). *Universal and Transferable Adversarial Attacks on Aligned Language Models (GCG).* arXiv.
26. Chao et al. (2023). *Jailbreaking Black Box LLMs in Twenty Queries (PAIR).* arXiv.
27. Chao et al. (2024). *JailbreakBench.* NeurIPS Datasets & Benchmarks.
28. Xu et al. (2020). *Adversarial Attacks and Defenses in Images, Graphs and Text: A Review.* IJAC.
29. Long et al. (2022). *A survey on adversarial attacks in computer vision.* Computers & Security.
30. Zhou et al. (2022). *Adversarial Attacks and Defenses in Deep Learning: From a Perspective of Cybersecurity.* ACM CSUR.

# Adversarial Attacks and Defenses Demo (`Foundation_GenAI_Demo`)

Dự án thực nghiệm minh họa toàn diện lý thuyết **Tấn công và Phòng thủ Đối kháng trong các lĩnh vực Học máy** từ 3 bài báo khảo sát R10 (*Xu et al. 2020*, *Long et al. 2022*, *Zhou et al. 2022*), hệ thống đánh giá [METRICS_FRAMEWORK.md](METRICS_FRAMEWORK.md) và các chuẩn SOTA 2023–2025 (*RobustBench/AutoAttack*, *ICML 2023 Diffusion-AT*, *ICCV 2023 Adaptive EOT*, *NeurIPS 2024 JailbreakBench*, *NIST AI 100-2e2025*).

## 1. Cấu trúc mã nguồn & Các luồng Demo

```text
Foundation_GenAI_Demo/
├── configs/default.yaml              # Cấu hình siêu tham số chuẩn hóa
├── METRICS_FRAMEWORK.md              # Khung lý thuyết metric & 33 nguồn tham khảo (tới 2025)
├── R10_Adversarial_Attacks_and_Defenses.ipynb  # Notebook 10 bước chuẩn hóa cho Google Colab GPU T4
├── src/
│   ├── data.py, models.py, trainer.py
│   ├── attacks.py, attacks_extra.py  # FGSM/BIM/PGD (Untargeted & Targeted), DeepFool, C&W, Square, Geometric, UAP, Backdoor
│   ├── defenses.py                   # Randomized Smoothing (Stage 1), Distillation/PGD-AT (Stage 2), RandResizePad (Stage 3), Calibrated Feature Squeezing (Stage 5), Defense-in-Depth
│   ├── visualize.py                  # Grad-CAM Attention Shift, Backdoor & Multi-attack Visualizer
│   ├── text_domain.py                # NLP Sentiment Classifier, DeepWordBug, Synonym & Spell Normalization
│   └── graph_domain.py               # 2-layer GCN Financial Fraud, Zügner Edge Attack & GCN-Jaccard Defense
├── scripts/
│   ├── train.py                      # --mode std | pgd_at | distilled | backdoor
│   ├── eval_attacks.py               # Bảng so sánh nhanh cơ bản
│   ├── eval_metrics.py               # Metrics cơ bản
│   ├── eval_cv_suite.py              # Bộ đánh giá CV toàn diện (Targeted, Square, Distillation, Backdoor, Defense-in-Depth, Smoothing)
│   ├── demo_single.py                # Minh họa 1 mẫu CIFAR-10
│   ├── demo_imagenet_gradcam.py      # Ảnh 224x224 ImageNet ResNet-18/MobileNetV2 + Grad-CAM
│   ├── demo_sota_robustbench.py      # [SOTA 1] RobustBench + AutoAttack (Standard vs PGD-AT vs Wang2023Better)
│   ├── demo_adaptive_eot.py          # [SOTA 2] Adaptive Evaluation (Naive PGD vs Adaptive PGD+EOT — ICCV 2023)
│   ├── demo_sota_jailbreakbench.py   # [SOTA 3] JailbreakBench LLM (GCG vs PAIR — NeurIPS 2024 & NIST 2025)
│   ├── demo_text.py                  # Đa miền NLP (Text)
│   └── demo_graph.py                 # Đa miền Đồ thị (GCN Financial Fraud)
└── outputs/                          # Toàn bộ bảng CSV/JSON và hình ảnh PNG báo cáo
```

## 2. Hướng dẫn chạy lấy số liệu chính trên Google Colab (GPU T4)

### Bước chuẩn bị (trên máy local — làm 1 lần)
Đẩy nhánh mới `feat/cv-multidomain` lên GitHub để Colab clone được mã nguồn mới nhất:
```bash
git add -A
git commit -m "Upgrade CV APT suite, Text/Graph multi-domain, SOTA demos & Colab notebook"
git push -u origin feat/cv-multidomain
```

### Thực thi trên Google Colab
1. Mở [Google Colab](https://colab.research.google.com/) → **File → Upload notebook** → chọn file `R10_Adversarial_Attacks_and_Defenses.ipynb`.
2. Chọn GPU: **Runtime → Change runtime type → T4 GPU → Save**.
3. Chạy tuần tự từ **Bước 0 → Bước 10**:
   - **Bước 0:** *(Tùy chọn)* Đặt `USE_DRIVE = True` để tự động lưu `outputs/` và 4 checkpoints lên Google Drive.
   - **Bước 1–2:** Clone nhánh `feat/cv-multidomain`, kiểm tra GPU T4 và cài `requirements.txt` + `robustbench` + `jailbreakbench`.
   - **Bước 3 (~5–7 phút):** Huấn luyện 4 mô hình CIFAR-10 (`std`, `pgd_at`, `distilled`, `backdoor`).
   - **Bước 4–5 (~2 phút):** Chạy `eval_attacks.py`, `eval_metrics.py`, `demo_single.py` và `eval_cv_suite.py`.
   - **Bước 6 (~2–3 phút):** Chạy `demo_sota_robustbench.py` (`Standard` vs `PGD-AT` vs `Wang2023Better_WRN-28-10` dưới `PGD-10` & `AutoAttack`).
   - **Bước 7 (~1 phút):** Chạy `demo_adaptive_eot.py` (`Naive PGD` vs `Adaptive PGD+EOT`) và `demo_imagenet_gradcam.py`.
   - **Bước 8 (~15 giây):** Chạy `demo_text.py`, `demo_graph.py` và `demo_sota_jailbreakbench.py`.
   - **Bước 9–10:** Xem toàn bộ bảng/hình trong Colab và tải file `adv_demo_outputs.zip` về máy.

*Tổng thời gian chạy trọn bộ 10 bước trên Google Colab T4: **~12–15 phút**.*

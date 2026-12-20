# Adversarial Attacks and Defenses Demo (`adv_demo`)

Dự án Python demo các phương pháp tấn công đối kháng (**FGSM, BIM, PGD, DeepFool**) và phòng thủ (**PGD-AT, Input Transformation / Bit-depth Reduction, Spatial Smoothing, Feature Squeezing Detector**) trên **CIFAR-10** hoặc bộ dữ liệu ảnh tùy chỉnh (**ImageFolder**, ví dụ tải từ Zenodo `14177541`).

## Cấu trúc thư mục
```text
adv_demo/
├── configs/default.yaml
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── models.py
│   ├── attacks.py
│   ├── defenses.py
│   ├── trainer.py
│   └── visualize.py
├── scripts/
│   ├── train.py
│   ├── eval_attacks.py
│   └── demo_single.py
├── requirements.txt
└── README.md
```

## Cách chạy nhanh (trên máy local hoặc Google Colab GPU)

Link đến Colab: https://colab.research.google.com/drive/1OwmWH_H3PsPV5J3_luFiX6gZUD3MnPgy?usp=sharing

```bash
pip install -r requirements.txt

# 1. Huấn luyện mô hình chuẩn (Standard) và phòng thủ (PGD-AT)
python scripts/train.py --mode std --epochs 10
python scripts/train.py --mode pgd_at --epochs 10

# 2. Đánh giá so sánh Attacks vs Defenses
python scripts/eval_attacks.py

# 3. Xuất ảnh minh họa (Clean vs FGSM vs PGD vs DeepFool + Noise x10)
python scripts/demo_single.py --index 0
```

## Chuyển sang dữ liệu Zenodo / ImageFolder
1. Giải nén dữ liệu theo cấu trúc `data/zenodo_ds/train/<class_name>/*.png` và `data/zenodo_ds/test/<class_name>/*.png`.
2. Sửa `dataset: imagefolder` và `data_dir: ./data/zenodo_ds` trong `configs/default.yaml`.

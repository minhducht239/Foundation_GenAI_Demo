"""
High-Resolution (224x224) Computer Vision Demo:
- Pretrained ImageNet ResNet-18 (White-box source) & MobileNetV2 (Black-box transfer target)
- Untargeted & Targeted PGD (eps = 4/255 chuẩn RobustBench ImageNet, Slide 10)
- Grad-CAM Attention Shift Visualization (Long et al. 2022, Slide 29)
- Stage 3 Random Resize & Pad Defense (Zhou et al. Table 4, Slide 61)
- Stage 5 Imperceptibility (L0, L2, Linf, PSNR, SSIM) & Feature Squeezing Score
"""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models import MobileNet_V2_Weights, ResNet18_Weights
import torchvision.transforms as T

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.attacks import pgd_attack
from src.attacks_extra import compute_imperceptibility_metrics
from src.defenses import feature_squeezing_scores, random_resize_pad
from src.visualize import GradCAM, visualize_gradcam_shift


class NormalizedModel(nn.Module):
    """Bọc chuẩn hóa ImageNet vào trong model để đầu vào luôn nằm trong miền [0, 1]."""

    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.base_model = base_model
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.base_model((x - self.mean) / self.std)


def make_synthetic_stop_sign(size: int = 224) -> Image.Image:
    """Tạo ảnh biển báo STOP sắc nét 224x224 (mô phỏng ví dụ xe tự hành ở Slide 4, 6, 59) khi không truyền ảnh ngoài."""
    img = Image.new("RGB", (size, size), (135, 190, 235))  # Nền trời xanh
    draw = ImageDraw.Draw(img)
    # Đường phố / hậu cảnh nhẹ
    draw.rectangle([0, int(size * 0.72), size, size], fill=(95, 110, 95))
    # Cột biển báo
    cx, cy = size // 2, int(size * 0.46)
    draw.rectangle([cx - 6, cy + 55, cx + 6, size], fill=(120, 125, 130))

    # Bát giác đỏ có viền trắng
    def octagon(radius):
        pts = []
        for k in range(8):
            ang = np.deg2rad(22.5 + k * 45.0)
            pts.append((cx + radius * np.cos(ang), cy + radius * np.sin(ang)))
        return pts

    draw.polygon(octagon(78), fill=(255, 255, 255), outline=(40, 40, 40))
    draw.polygon(octagon(72), fill=(205, 20, 25))
    draw.polygon(octagon(66), outline=(255, 255, 255))

    # Chữ STOP lớn ở giữa (tương thích cả Windows lẫn Linux/Google Colab)
    font = None
    for font_name in [
        "arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "DejaVuSans-Bold.ttf",
    ]:
        try:
            font = ImageFont.truetype(font_name, 44)
            break
        except Exception:
            continue
    if font is None:
        try:
            font = ImageFont.load_default(size=44)
        except Exception:
            font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), "STOP", font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((cx - tw / 2, cy - th / 2 - 4), "STOP", fill=(255, 255, 255), font=font)
    return img


def load_image_tensor(image_path: str | None) -> torch.Tensor:
    if image_path and Path(image_path).exists():
        pil_img = Image.open(image_path).convert("RGB")
    else:
        pil_img = make_synthetic_stop_sign(224)
        sample_dir = PROJECT_ROOT / "outputs"
        sample_dir.mkdir(parents=True, exist_ok=True)
        pil_img.save(sample_dir / "sample_stop_sign_224.png")
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor()])
    return tf(pil_img)


def top1_str(logits: torch.Tensor, categories: list[str]) -> tuple[int, float, str]:
    probs = F.softmax(logits, dim=1)[0]
    idx = int(probs.argmax().item())
    conf = float(probs[idx].item() * 100.0)
    return idx, conf, f"{categories[idx]} ({conf:.1f}%)"


def main():
    parser = argparse.ArgumentParser(description="High-Res ImageNet + Grad-CAM Adversarial Demo")
    parser.add_argument("--image", type=str, default=None, help="Đường dẫn ảnh RGB tùy chọn (nếu bỏ trống sẽ tạo biển báo STOP 224x224)")
    parser.add_argument("--eps", type=float, default=4 / 255, help="Ngân sách L_inf (mặc định 4/255 theo chuẩn RobustBench ImageNet)")
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--target-class", type=int, default=None, help="Nếu đặt ID lớp ImageNet (vd 817=sports car), chạy Targeted PGD")
    parser.add_argument("--save", type=str, default=str(PROJECT_ROOT / "outputs" / "imagenet_gradcam_demo.png"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading pretrained ImageNet ResNet-18 & MobileNetV2 on {device}...")

    r18_weights = ResNet18_Weights.DEFAULT
    mv2_weights = MobileNet_V2_Weights.DEFAULT
    categories = r18_weights.meta["categories"]

    resnet = NormalizedModel(torchvision.models.resnet18(weights=r18_weights)).to(device).eval()
    mobilenet = NormalizedModel(torchvision.models.mobilenet_v2(weights=mv2_weights)).to(device).eval()

    img = load_image_tensor(args.image).to(device)
    img_b = img.unsqueeze(0)

    # 1. Clean predictions & Grad-CAM
    gradcam = GradCAM(resnet, resnet.base_model.layer4[-1])
    clean_cam, clean_logits_r18 = gradcam.generate(img_b)
    clean_idx, clean_conf, clean_str = top1_str(clean_logits_r18, categories)
    with torch.no_grad():
        _, _, mv2_clean_str = top1_str(mobilenet(img_b), categories)

    # 2. PGD Attack (Untargeted hoặc Targeted)
    if args.target_class is not None:
        lbl = torch.tensor([args.target_class], device=device)
        adv_b = pgd_attack(resnet, img_b, lbl, eps=args.eps, alpha=args.eps / 4, steps=args.steps, targeted=True)
        atk_title = f"Targeted PGD -> {categories[args.target_class]} (eps={args.eps*255:.0f}/255)"
    else:
        lbl = torch.tensor([clean_idx], device=device)
        adv_b = pgd_attack(resnet, img_b, lbl, eps=args.eps, alpha=args.eps / 4, steps=args.steps, targeted=False)
        atk_title = f"Untargeted PGD (eps={args.eps*255:.0f}/255)"

    adv_cam, adv_logits_r18 = gradcam.generate(adv_b)
    adv_idx, adv_conf, adv_str = top1_str(adv_logits_r18, categories)
    gradcam.close()

    # 3. Black-box Transferability trên MobileNetV2
    with torch.no_grad():
        _, _, mv2_adv_str = top1_str(mobilenet(adv_b), categories)
        # 4. Stage 3 Purification: Random Resize & Pad (lấy trung bình 5 lần ngẫu nhiên)
        pur_probs = sum(F.softmax(resnet(random_resize_pad(adv_b, 0.85, 0.98)), dim=1) for _ in range(5)) / 5.0
        pur_idx = int(pur_probs[0].argmax().item())
        pur_str = f"{categories[pur_idx]} ({pur_probs[0, pur_idx].item()*100:.1f}%)"

    # 5. Stage 5 Imperceptibility & Feature Squeezing Score
    imp = compute_imperceptibility_metrics(img_b, adv_b)
    fs_clean = float(feature_squeezing_scores(resnet, img_b, bits=4, use_median=True)[0].item())
    fs_adv = float(feature_squeezing_scores(resnet, adv_b, bits=4, use_median=True)[0].item())

    transfer_str = f"Transfer MobileNetV2: {mv2_adv_str}\nAfter RandResizePad: {pur_str}"
    visualize_gradcam_shift(
        img_b[0],
        adv_b[0],
        clean_cam,
        adv_cam,
        clean_str,
        adv_str,
        transfer_str,
        imp,
        attack_title=atk_title,
        save_path=args.save,
    )

    result = {
        "attack": atk_title,
        "resnet18_clean": clean_str,
        "resnet18_adv": adv_str,
        "mobilenetv2_clean": mv2_clean_str,
        "mobilenetv2_transfer_adv": mv2_adv_str,
        "resnet18_after_rand_resize_pad": pur_str,
        "imperceptibility": imp,
        "feature_squeezing_l1_clean": round(fs_clean, 4),
        "feature_squeezing_l1_adv": round(fs_adv, 4),
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    out_json = Path(args.save).with_suffix(".json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()

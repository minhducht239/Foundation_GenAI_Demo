"""
Demo SOTA 2 (Adaptive Evaluation — Lee & Kim, ICCV 2023 Oral & Athalye et al., ICML 2018):
Chứng minh "An toàn giả" (False Security / Randomized Gradient Masking) của phòng thủ thanh lọc ngẫu nhiên:
  - Hệ thống phòng thủ Stage 3: Random Resize & Pad + Gaussian Denoising Noise.
  - So sánh trực diện trên CÙNG ngân sách nhiễu L_inf:
      1) Clean (mốc sạch qua tầng phòng thủ)
      2) Naive PGD (Non-adaptive: tính gradient bỏ qua tầng ngẫu nhiên hóa -> phòng thủ tưởng như an toàn!)
      3) Adaptive PGD + EOT (Expectation Over Transformation: lấy kỳ vọng gradient qua M lần ngẫu nhiên hóa -> phá sập phòng thủ!)

Hỗ trợ 2 chế độ:
  - --mode cifar10 (mặc định khi có checkpoints/std_model.pt — chạy trên Colab GPU với n=100 ảnh CIFAR-10)
  - --mode imagenet (dùng pretrained ResNet-18 trên ảnh 224x224 — chạy ngay trên CPU không cần checkpoint!)

Xuất:
  - outputs/adaptive_eot_metrics.csv
  - outputs/adaptive_eot_demo.png (nửa trên: biểu đồ so sánh; nửa dưới: output trực quan trên cùng 1 ảnh)
"""

import argparse
from pathlib import Path
import sys
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models import ResNet18_Weights
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.demo_imagenet_gradcam import NormalizedModel, load_image_tensor
from src.attacks import pgd_attack
from src.attacks_extra import compute_imperceptibility_metrics
from src.data import get_dataloaders
from src.defenses import random_resize_pad
from src.models import build_model


def stochastic_purify(x: torch.Tensor, min_scale: float = 0.85, noise_std: float = 0.02) -> torch.Tensor:
    """Tầng thanh lọc ngẫu nhiên khả vi (Random Resize & Pad + Gaussian Smoothing Noise)."""
    x_rp = random_resize_pad(x, min_scale=min_scale, max_scale=1.0)
    if noise_std > 0:
        x_rp = torch.clamp(x_rp + torch.randn_like(x_rp) * noise_std, 0.0, 1.0)
    return x_rp


@torch.no_grad()
def predict_randomized(model: nn.Module, x: torch.Tensor, n_eval_eot: int = 10, min_scale: float = 0.85, noise_std: float = 0.02):
    """Dự đoán bằng trung bình xác suất qua `n_eval_eot` lần thanh lọc ngẫu nhiên."""
    model.eval()
    prob_sum = None
    for _ in range(n_eval_eot):
        p = F.softmax(model(stochastic_purify(x, min_scale=min_scale, noise_std=noise_std)), dim=1)
        prob_sum = p if prob_sum is None else (prob_sum + p)
    probs = prob_sum / n_eval_eot
    return probs.argmax(dim=1), probs


def pgd_eot_attack(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    eps: float = 8 / 255,
    alpha: float = 2 / 255,
    steps: int = 15,
    eot_samples: int = 10,
    min_scale: float = 0.85,
    noise_std: float = 0.02,
) -> torch.Tensor:
    """Adaptive PGD + EOT (Athalye et al. ICML 2018; khuyến nghị chuẩn của Lee & Kim ICCV 2023 Oral).
    Ở mỗi bước lặp, ước lượng kỳ vọng gradient qua M phép biến đổi ngẫu nhiên:
      g_EOT = (1/M) * sum_{m=1}^M grad_x L(f(T_m(x_t)), y)
    """
    device = next(model.parameters()).device
    model.eval()
    ori = images.clone().detach().to(device)
    y = labels.to(device)

    adv = torch.clamp(ori + torch.empty_like(ori).uniform_(-eps, eps), 0.0, 1.0).detach()

    for _ in range(steps):
        grad_accum = torch.zeros_like(adv)
        for _ in range(eot_samples):
            x_var = adv.clone().detach().requires_grad_(True)
            x_pur = stochastic_purify(x_var, min_scale=min_scale, noise_std=noise_std)
            loss = F.cross_entropy(model(x_pur), y)
            model.zero_grad()
            loss.backward()
            grad_accum += x_var.grad.detach()
        grad_mean = grad_accum / eot_samples

        adv = adv + alpha * grad_mean.sign()
        eta = torch.clamp(adv - ori, min=-eps, max=eps)
        adv = torch.clamp(ori + eta, min=0.0, max=1.0).detach()

    return adv.detach()


def main():
    parser = argparse.ArgumentParser(description="Adaptive Evaluation Demo: Naive PGD vs Adaptive PGD+EOT (ICCV 2023)")
    parser.add_argument("--mode", choices=["auto", "cifar10", "imagenet"], default="auto")
    parser.add_argument("--n-examples", type=int, default=100)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--eot-samples", type=int, default=10)
    parser.add_argument("--eval-eot", type=int, default=10)
    parser.add_argument("--eps", type=float, default=None)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default.yaml"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    std_ckpt = PROJECT_ROOT / "checkpoints" / "std_model.pt"
    mode = args.mode
    if mode == "auto":
        mode = "cifar10" if std_ckpt.exists() else "imagenet"

    torch.manual_seed(42)
    np.random.seed(42)

    if mode == "cifar10":
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        cfg["eval_limit"] = args.n_examples
        _, test_loader, _, classes = get_dataloaders(cfg)
        model = build_model(num_classes=len(classes), small_input=True)
        model.load_state_dict(torch.load(std_ckpt, map_location=device))
        model = model.to(device).eval()

        all_x = torch.cat([x for x, _ in test_loader], dim=0).to(device)
        all_y = torch.cat([y for _, y in test_loader], dim=0).to(device)
        eps = args.eps if args.eps is not None else 8 / 255
        alpha = eps / 4.0
        min_scale, noise_std = 0.84, 0.025
        dataset_label = f"CIFAR-10 (n={len(all_y)}, eps={eps*255:.0f}/255)"
    else:
        weights = ResNet18_Weights.DEFAULT
        classes = weights.meta["categories"]
        model = NormalizedModel(torchvision.models.resnet18(weights=weights)).to(device).eval()
        # Tạo batch nhỏ từ ảnh STOP sign 224x224 với 8 góc/độ sáng nhẹ để kiểm thử định lượng ngay trên CPU
        base_img = load_image_tensor(None).to(device)
        import torchvision.transforms.functional as TF
        imgs = []
        for ang, br in [(0, 1.0), (-5, 1.0), (5, 1.0), (0, 0.92), (0, 1.08), (-3, 0.95), (3, 1.05), (0, 0.97)]:
            im = torch.clamp(TF.rotate(base_img, ang) * br, 0.0, 1.0)
            imgs.append(im)
        all_x = torch.stack(imgs, dim=0)
        with torch.no_grad():
            all_y = model(all_x).argmax(dim=1)
        eps = args.eps if args.eps is not None else 4 / 255
        alpha = eps / 4.0
        min_scale, noise_std = 0.80, 0.03
        dataset_label = f"ImageNet STOP Sign Variants (n={len(all_y)}, eps={eps*255:.0f}/255)"

    print(f"[Adaptive EOT Demo] Mode={mode} | Device={device} | {dataset_label}")

    # 1. Clean qua phòng thủ ngẫu nhiên
    clean_pred_raw = model(all_x).argmax(dim=1)
    clean_pred_def, clean_probs_def = predict_randomized(model, all_x, n_eval_eot=args.eval_eot, min_scale=min_scale, noise_std=noise_std)
    clean_acc_raw = 100.0 * (clean_pred_raw == all_y).float().mean().item()
    clean_acc_def = 100.0 * (clean_pred_def == all_y).float().mean().item()

    # 2. Naive PGD (Non-adaptive — bỏ qua tầng ngẫu nhiên)
    t0 = time.perf_counter()
    naive_chunks = []
    bs = 32 if mode == "cifar10" else 4
    for i in range(0, len(all_x), bs):
        naive_chunks.append(pgd_attack(model, all_x[i:i + bs], all_y[i:i + bs], eps=eps, alpha=alpha, steps=args.steps))
    x_naive = torch.cat(naive_chunks, dim=0)
    t_naive = time.perf_counter() - t0

    naive_pred_raw = model(x_naive).argmax(dim=1)
    naive_pred_def, naive_probs_def = predict_randomized(model, x_naive, n_eval_eot=args.eval_eot, min_scale=min_scale, noise_std=noise_std)

    # 3. Adaptive PGD + EOT (biết tầng ngẫu nhiên, lấy kỳ vọng gradient)
    t0 = time.perf_counter()
    eot_chunks = []
    for i in range(0, len(all_x), bs):
        eot_chunks.append(
            pgd_eot_attack(
                model, all_x[i:i + bs], all_y[i:i + bs],
                eps=eps, alpha=alpha, steps=args.steps,
                eot_samples=args.eot_samples, min_scale=min_scale, noise_std=noise_std,
            )
        )
    x_eot = torch.cat(eot_chunks, dim=0)
    t_eot = time.perf_counter() - t0

    eot_pred_raw = model(x_eot).argmax(dim=1)
    eot_pred_def, eot_probs_def = predict_randomized(model, x_eot, n_eval_eot=args.eval_eot, min_scale=min_scale, noise_std=noise_std)

    def build_row(defense_name, attack_name, clean_p, adv_p, xc, xa, elapsed):
        c_acc = 100.0 * (clean_p == all_y).float().mean().item()
        a_acc = 100.0 * (adv_p == all_y).float().mean().item()
        mask = (clean_p == all_y)
        asr = 100.0 * ((adv_p != all_y) & mask).sum().item() / max(mask.sum().item(), 1)
        imp = compute_imperceptibility_metrics(xc, xa)
        return {
            "defense": defense_name,
            "attack": attack_name,
            "n": int(len(all_y)),
            "clean_acc_pct": round(c_acc, 2),
            "adv_acc_pct": round(a_acc, 2),
            "asr_pct": round(asr, 2),
            "mean_linf": imp["mean_linf"],
            "mean_l2": imp["mean_l2"],
            "psnr_db": imp["psnr_db"],
            "ssim": imp["ssim"],
            "time_s": round(elapsed, 2),
        }

    rows = [
        build_row("No Defense (Base)", "Clean", clean_pred_raw, clean_pred_raw, all_x, all_x, 0.0),
        build_row("No Defense (Base)", "Naive PGD", clean_pred_raw, naive_pred_raw, all_x, x_naive, t_naive),
        build_row("RandResizePad + Noise", "Clean", clean_pred_def, clean_pred_def, all_x, all_x, 0.0),
        build_row("RandResizePad + Noise", "Naive PGD (Non-Adaptive)", clean_pred_def, naive_pred_def, all_x, x_naive, t_naive),
        build_row("RandResizePad + Noise", f"Adaptive PGD+EOT (M={args.eot_samples})", clean_pred_def, eot_pred_def, all_x, x_eot, t_eot),
    ]
    df = pd.DataFrame(rows)
    print("\n=== ADAPTIVE EVALUATION (NAIVE PGD vs ADAPTIVE PGD+EOT) ===")
    print(df.to_string(index=False))
    csv_path = out_dir / "adaptive_eot_metrics.csv"
    df.to_csv(csv_path, index=False)

    # Chọn mẫu điển hình: Clean đúng, Naive PGD bị phòng thủ cứu đúng, Adaptive PGD+EOT phá sập!
    sample_idx = 0
    for i in range(len(all_y)):
        y_i = int(all_y[i].item())
        if int(clean_pred_def[i]) == y_i and int(naive_pred_def[i]) == y_i and int(eot_pred_def[i]) != y_i:
            sample_idx = i
            break

    # Vẽ hình kết hợp (Nửa trên: biểu đồ Accuracy; Nửa dưới: Output trực quan trên cùng 1 ảnh)
    fig = plt.figure(figsize=(13.5, 8.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0])
    fig.suptitle(
        f"Adaptive Evaluation (ICCV 2023 Principle): Naive PGD (False Security) vs Adaptive PGD+EOT | {dataset_label}",
        fontsize=12,
        fontweight="bold",
    )

    ax_bar = fig.add_subplot(gs[0, :])
    bar_labels = [
        "Base Model\n(Clean)",
        "Base Model\n(Naive PGD)",
        "RandPurify\n(Clean)",
        "RandPurify +\nNaive PGD\n(False Security!)",
        f"RandPurify +\nAdaptive PGD+EOT\n(M={args.eot_samples}, Broken!)",
    ]
    bar_vals = [r["adv_acc_pct"] for r in rows]
    bar_colors = ["#22c55e", "#94a3b8", "#10b981", "#f59e0b", "#ef4444"]
    bars = ax_bar.bar(bar_labels, bar_vals, color=bar_colors, width=0.52)
    ax_bar.set_ylim(0, 114)
    ax_bar.set_ylabel("Accuracy (%)")
    ax_bar.set_title("Randomization Defense looks strong against Naive PGD, but collapses under Adaptive PGD+EOT", fontsize=10.5)
    for b, v in zip(bars, bar_vals):
        ax_bar.text(b.get_x() + b.get_width() / 2, v + 2.2, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=10)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.4)

    def fmt_p(probs_t, idx):
        p = probs_t[idx]
        k = int(p.argmax().item())
        return f"{classes[k]} ({p[k].item()*100:.1f}%)"

    y_true_name = classes[int(all_y[sample_idx].item())]
    imp_n = compute_imperceptibility_metrics(all_x[sample_idx], x_naive[sample_idx])
    imp_e = compute_imperceptibility_metrics(all_x[sample_idx], x_eot[sample_idx])

    sample_panels = [
        (all_x[sample_idx], f"1. Clean Input\nTrue: {y_true_name}\nRandPurify: {fmt_p(clean_probs_def, sample_idx)}"),
        (x_naive[sample_idx], f"2. Naive PGD (Non-Adaptive)\nRandPurify: {fmt_p(naive_probs_def, sample_idx)}\nSSIM={imp_n['ssim']:.3f} | PSNR={imp_n['psnr_db']:.1f} dB"),
        (x_eot[sample_idx], f"3. Adaptive PGD + EOT (M={args.eot_samples})\nRandPurify: {fmt_p(eot_probs_def, sample_idx)}\nSSIM={imp_e['ssim']:.3f} | PSNR={imp_e['psnr_db']:.1f} dB"),
    ]
    for col, (im_t, title) in enumerate(sample_panels):
        ax = fig.add_subplot(gs[1, col])
        ax.imshow(im_t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy())
        ax.set_title(title, fontsize=9.6, fontweight="bold")
        ax.axis("off")

    plt.tight_layout()
    fig_path = out_dir / "adaptive_eot_demo.png"
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {csv_path}\nSaved: {fig_path}")


if __name__ == "__main__":
    main()

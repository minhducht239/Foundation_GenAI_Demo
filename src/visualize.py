from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.attacks import deepfool_attack_single, fgsm_attack, pgd_attack
from src.attacks_extra import compute_imperceptibility_metrics


class GradCAM:
    """Grad-CAM trực quan hóa vùng chú ý (Attention Map) của CNN (Long et al. 2022 / Slide 29)."""

    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module, _inp, output):
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, image_batch: torch.Tensor, class_idx: int = None):
        self.model.eval()
        x = image_batch.clone().detach().requires_grad_(True)
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1)[0].item())

        self.model.zero_grad()
        score = logits[0, class_idx]
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        if cam.max() > 1e-8:
            cam = cam / cam.max()
        return cam.cpu().numpy(), logits.detach()

    def close(self):
        for h in self._handles:
            h.remove()


def overlay_heatmap(img_hwc: np.ndarray, cam_hw: np.ndarray, alpha: float = 0.45):
    """Phủ bản đồ nhiệt Grad-CAM (jet colormap) lên ảnh RGB trong miền [0, 1]."""
    heatmap = plt.get_cmap("jet")(cam_hw)[..., :3]
    blended = (1.0 - alpha) * img_hwc + alpha * heatmap
    return np.clip(blended, 0.0, 1.0)


def visualize_attacks(
    model,
    image,
    label,
    classes,
    device,
    eps=8 / 255,
    alpha=2 / 255,
    pgd_steps=10,
    df_iter=20,
    save_path="outputs/adversarial_demo.png",
):
    model.eval()
    img_b = image.unsqueeze(0).to(device)
    lbl_b = torch.tensor([label]).to(device)

    adv_fgsm = fgsm_attack(model, img_b, lbl_b, eps=eps)[0]
    adv_pgd = pgd_attack(model, img_b, lbl_b, eps=eps, alpha=alpha, steps=pgd_steps)[0]
    adv_df = deepfool_attack_single(model, image.to(device), max_iter=df_iter, num_classes=len(classes))

    items = [
        ("Clean", image.to(device)),
        ("FGSM", adv_fgsm),
        ("PGD", adv_pgd),
        ("DeepFool", adv_df),
    ]

    fig, axes = plt.subplots(2, len(items), figsize=(13, 6.5))
    for i, (title, x) in enumerate(items):
        with torch.no_grad():
            prob = F.softmax(model(x.unsqueeze(0)), dim=1)[0]
            pred = prob.argmax().item()
            conf = prob[pred].item() * 100.0

        axes[0, i].imshow(x.detach().cpu().permute(1, 2, 0).numpy())
        axes[0, i].set_title(f"{title}\nPred: {classes[pred]} ({conf:.1f}%)\nTrue: {classes[label]}", fontsize=10)
        axes[0, i].axis("off")

        diff = x.detach().cpu() - image.cpu()
        diff_vis = torch.clamp(diff * 10 + 0.5, 0.0, 1.0).permute(1, 2, 0).numpy()
        imp = compute_imperceptibility_metrics(image.cpu(), x.detach().cpu())
        axes[1, i].imshow(diff_vis)
        axes[1, i].set_title(
            f"Noise x10 | SSIM={imp['ssim']:.3f}\nL_inf={imp['mean_linf']:.3f} | L2={imp['mean_l2']:.2f}",
            fontsize=9,
        )
        axes[1, i].axis("off")

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved visualization to: {save_path}")


def visualize_gradcam_shift(
    clean_img: torch.Tensor,
    adv_img: torch.Tensor,
    clean_cam: np.ndarray,
    adv_cam: np.ndarray,
    clean_label_str: str,
    adv_label_str: str,
    transfer_str: str,
    imp_metrics: dict,
    attack_title: str = "PGD Attack",
    save_path: str = "outputs/imagenet_gradcam_demo.png",
):
    """Xuất hình 2x3 minh họa Attention Shift (Grad-CAM) & Imperceptibility (SSIM/PSNR/Lp)."""
    clean_np = clean_img.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    adv_np = adv_img.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    diff_np = np.clip((adv_np - clean_np) * 10.0 + 0.5, 0.0, 1.0)

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
    fig.suptitle(
        f"High-Res CV Attack & Attention Shift ({attack_title}) | "
        f"L_inf={imp_metrics['mean_linf']:.4f}, L2={imp_metrics['mean_l2']:.2f}, "
        f"PSNR={imp_metrics['psnr_db']:.1f} dB, SSIM={imp_metrics['ssim']:.4f}",
        fontsize=12,
        fontweight="bold",
    )

    axes[0, 0].imshow(clean_np)
    axes[0, 0].set_title(f"Original Image x\nResNet-18: {clean_label_str}", fontsize=10)
    axes[0, 0].axis("off")

    axes[0, 1].imshow(diff_np)
    axes[0, 1].set_title(f"Amplified Perturbation (x10)\nL0 modified: {imp_metrics['l0_pct']:.1f}% pixels", fontsize=10)
    axes[0, 1].axis("off")

    axes[0, 2].imshow(adv_np)
    axes[0, 2].set_title(f"Adversarial Image x' = x + delta\nResNet-18: {adv_label_str}\n{transfer_str}", fontsize=9.5)
    axes[0, 2].axis("off")

    axes[1, 0].imshow(overlay_heatmap(clean_np, clean_cam))
    axes[1, 0].set_title("Grad-CAM on Clean Image\n(Focuses on semantic object)", fontsize=10)
    axes[1, 0].axis("off")

    cam_diff = np.abs(adv_cam - clean_cam)
    im = axes[1, 1].imshow(cam_diff, cmap="magma", vmin=0.0, vmax=1.0)
    axes[1, 1].set_title("Attention Shift Map |CAM(x') - CAM(x)|", fontsize=10)
    axes[1, 1].axis("off")
    fig.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.04)

    axes[1, 2].imshow(overlay_heatmap(adv_np, adv_cam))
    axes[1, 2].set_title("Grad-CAM on Adversarial Image\n(Attention distracted / shifted)", fontsize=10)
    axes[1, 2].axis("off")

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved Grad-CAM visualization to: {save_path}")


def visualize_backdoor_demo(
    clean_img: torch.Tensor,
    trig_img: torch.Tensor,
    preds_dict: dict,
    true_label_name: str,
    target_label_name: str,
    save_path: str = "outputs/backdoor_demo.png",
):
    """So sánh trực quan Clean Model vs Backdoored Model trên ảnh sạch và ảnh gắn trigger."""
    clean_np = clean_img.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    trig_np = trig_img.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    fig.suptitle(
        f"BadNets Backdoor Attack | True: '{true_label_name}' -> Backdoor Target: '{target_label_name}'",
        fontsize=11,
        fontweight="bold",
    )

    axes[0].imshow(clean_np)
    axes[0].set_title(
        f"Clean Image (No Trigger)\n"
        f"Clean Model: {preds_dict['clean_on_clean']}\n"
        f"Backdoor Model: {preds_dict['bd_on_clean']}",
        fontsize=9.5,
    )
    axes[0].axis("off")

    axes[1].imshow(trig_np)
    axes[1].set_title(
        f"Triggered Image (4x4 Corner Patch)\n"
        f"Clean Model: {preds_dict['clean_on_trig']}\n"
        f"Backdoor Model: {preds_dict['bd_on_trig']}",
        fontsize=9.5,
    )
    axes[1].axis("off")

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved Backdoor visualization to: {save_path}")

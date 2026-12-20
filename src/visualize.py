from pathlib import Path
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from src.attacks import deepfool_attack_single, fgsm_attack, pgd_attack


def visualize_attacks(model, image, label, classes, device, eps=8/255, alpha=2/255, pgd_steps=10, df_iter=20, save_path="outputs/adversarial_demo.png"):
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

    fig, axes = plt.subplots(2, len(items), figsize=(12, 6))
    for i, (title, x) in enumerate(items):
        with torch.no_grad():
            prob = F.softmax(model(x.unsqueeze(0)), dim=1)[0]
            pred = prob.argmax().item()
            conf = prob[pred].item() * 100.0

        axes[0, i].imshow(x.detach().cpu().permute(1, 2, 0).numpy())
        axes[0, i].set_title(f"{title}\nPred: {classes[pred]} ({conf:.1f}%)\nTrue: {classes[label]}")
        axes[0, i].axis("off")

        diff = x.detach().cpu() - image.cpu()
        diff_vis = torch.clamp(diff * 10 + 0.5, 0.0, 1.0).permute(1, 2, 0).numpy()
        l_inf = diff.abs().max().item()
        l2 = diff.norm().item()
        axes[1, i].imshow(diff_vis)
        axes[1, i].set_title(f"Noise x10\nL_inf={l_inf:.3f} | L2={l2:.2f}")
        axes[1, i].axis("off")

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved visualization to: {save_path}")

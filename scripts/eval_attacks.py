import argparse
from pathlib import Path
import sys
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.attacks import bim_attack, fgsm_attack, pgd_attack
from src.data import get_dataloaders
from src.defenses import detect_by_feature_squeezing, feature_squeeze_bit_depth
from src.models import build_model
from src.trainer import evaluate


def load_ckpt(model, path, device):
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device).eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_loader, _, classes = get_dataloaders(cfg)
    small_input = cfg.get("dataset", "cifar10").lower() == "cifar10" or cfg.get("image_size", 64) <= 64

    ckpt_dir = Path(cfg.get("checkpoint_dir", "checkpoints"))
    std_model = load_ckpt(build_model(len(classes), small_input), ckpt_dir / "std_model.pt", device)
    at_path = ckpt_dir / "pgd_at_model.pt"
    at_model = load_ckpt(build_model(len(classes), small_input), at_path, device) if at_path.exists() else None

    eps = float(cfg.get("eps", 8 / 255))
    alpha = float(cfg.get("alpha", 2 / 255))
    steps = int(cfg.get("pgd_steps", 10))
    bits = int(cfg.get("bit_depth", 4))
    thr = float(cfg.get("detect_threshold", 0.35))

    attacks = {
        "Clean": None,
        "FGSM": lambda m, x, y: fgsm_attack(m, x, y, eps=eps),
        "BIM": lambda m, x, y: bim_attack(m, x, y, eps=eps, alpha=alpha, steps=steps),
        "PGD": lambda m, x, y: pgd_attack(m, x, y, eps=eps, alpha=alpha, steps=steps),
    }

    print(f"\n{'Attack':<10} | {'Standard':>10} | {'Std+BitSq':>10} | {'PGD-AT':>10}")
    print("-" * 49)
    for name, atk in attacks.items():
        acc_std = evaluate(std_model, test_loader, device, attack_fn=atk)
        acc_sq = evaluate(
            std_model, test_loader, device, attack_fn=atk,
            defense_fn=lambda x: feature_squeeze_bit_depth(x, bits=bits),
        )
        acc_at = evaluate(at_model, test_loader, device, attack_fn=atk) if at_model else float("nan")
        print(f"{name:<10} | {acc_std:>9.2f}% | {acc_sq:>9.2f}% | {acc_at:>9.2f}%")

    imgs, lbls = next(iter(test_loader))
    imgs, lbls = imgs.to(device), lbls.to(device)
    adv_pgd = pgd_attack(std_model, imgs, lbls, eps=eps, alpha=alpha, steps=steps)
    det_clean, _ = detect_by_feature_squeezing(std_model, imgs, threshold=thr, bits=bits)
    det_adv, _ = detect_by_feature_squeezing(std_model, adv_pgd, threshold=thr, bits=bits)
    print(f"\n[Feature Squeezing Detector @ thresh={thr}]")
    print(f" - FPR (Clean bị gắn cờ nhầm): {100 * det_clean.float().mean().item():.2f}%")
    print(f" - TPR (PGD bị phát hiện)    : {100 * det_adv.float().mean().item():.2f}%")


if __name__ == "__main__":
    main()

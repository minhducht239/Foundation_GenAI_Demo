import argparse
from pathlib import Path
import sys
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import get_dataloaders
from src.models import build_model
from src.visualize import visualize_attacks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--ckpt", default="checkpoints/std_model.pt")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_set, classes = get_dataloaders(cfg)
    small_input = cfg.get("dataset", "cifar10").lower() == "cifar10" or cfg.get("image_size", 64) <= 64

    model = build_model(len(classes), small_input)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.to(device).eval()

    img, lbl = test_set[args.index]
    out_path = Path(cfg.get("output_dir", "outputs")) / f"adversarial_demo_{args.index}.png"
    visualize_attacks(
        model, img, lbl, classes, device,
        eps=float(cfg.get("eps", 8 / 255)),
        alpha=float(cfg.get("alpha", 2 / 255)),
        pgd_steps=int(cfg.get("pgd_steps", 10)),
        df_iter=int(cfg.get("deepfool_max_iter", 20)),
        save_path=str(out_path),
    )


if __name__ == "__main__":
    main()

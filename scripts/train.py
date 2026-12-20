import argparse
from pathlib import Path
import sys
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import get_dataloaders
from src.models import build_model
from src.trainer import train_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--mode", choices=["std", "pgd_at"], required=True)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    torch.manual_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training mode={args.mode} on device={device}")

    train_loader, _, _, classes = get_dataloaders(cfg)
    small_input = cfg.get("dataset", "cifar10").lower() == "cifar10" or cfg.get("image_size", 64) <= 64
    model = build_model(num_classes=len(classes), small_input=small_input)

    epochs = args.epochs or cfg.get("epochs", 10)
    model = train_model(
        model,
        train_loader,
        device=device,
        epochs=epochs,
        lr=cfg.get("lr", 0.05),
        momentum=cfg.get("momentum", 0.9),
        weight_decay=cfg.get("weight_decay", 5e-4),
        adv_train=(args.mode == "pgd_at"),
        eps=float(cfg.get("eps", 8 / 255)),
        alpha=float(cfg.get("alpha", 2 / 255)),
        steps=int(cfg.get("at_steps", 5)),
    )

    ckpt_dir = Path(cfg.get("checkpoint_dir", "checkpoints"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_path = ckpt_dir / f"{args.mode}_model.pt"
    torch.save(model.state_dict(), out_path)
    print(f"Saved checkpoint: {out_path}")


if __name__ == "__main__":
    main()

import argparse
from pathlib import Path
import sys
import torch
from torch.utils.data import DataLoader, Subset
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import get_dataloaders
from src.models import build_model
from src.trainer import train_backdoor_model, train_distilled_model, train_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--mode",
        choices=["std", "pgd_at", "distilled", "backdoor"],
        required=True,
        help="std | pgd_at | distilled (Gradient Masking T=100) | backdoor (BadNets Poisoning)",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None, help="Ghi đè batch_size (vd 256 cho GPU T4)")
    parser.add_argument("--skip-existing", action="store_true", help="Bỏ qua nếu checkpoint đã tồn tại")
    parser.add_argument("--train-limit", type=int, default=None, help="Giới hạn số mẫu train (dùng để test nhanh trên CPU)")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size

    ckpt_dir = Path(cfg.get("checkpoint_dir", "checkpoints"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_path = ckpt_dir / f"{args.mode}_model.pt"
    if args.skip_existing and out_path.exists():
        print(f"[Skip] Checkpoint already exists: {out_path}")
        return

    torch.manual_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training mode={args.mode} on device={device} | batch_size={cfg.get('batch_size')} | AMP={device.type == 'cuda'}", flush=True)

    train_loader, _, _, classes = get_dataloaders(cfg)
    if args.train_limit is not None:
        subset = Subset(train_loader.dataset, range(min(args.train_limit, len(train_loader.dataset))))
        train_loader = DataLoader(subset, batch_size=cfg.get("batch_size", 128), shuffle=True, num_workers=0)
        print(f"Using train subset: {len(subset)} samples")

    small_input = cfg.get("dataset", "cifar10").lower() == "cifar10" or cfg.get("image_size", 64) <= 64
    epochs = args.epochs or cfg.get("epochs", 10)
    lr = cfg.get("lr", 0.05)
    momentum = cfg.get("momentum", 0.9)
    weight_decay = cfg.get("weight_decay", 5e-4)

    if args.mode in ("std", "pgd_at"):
        model = build_model(num_classes=len(classes), small_input=small_input)
        model = train_model(
            model,
            train_loader,
            device=device,
            epochs=epochs,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            adv_train=(args.mode == "pgd_at"),
            eps=float(cfg.get("eps", 8 / 255)),
            alpha=float(cfg.get("alpha", 2 / 255)),
            steps=int(cfg.get("at_steps", 5)),
        )
    elif args.mode == "distilled":
        teacher = build_model(num_classes=len(classes), small_input=small_input)
        student = build_model(num_classes=len(classes), small_input=small_input)
        model = train_distilled_model(
            teacher,
            student,
            train_loader,
            device=device,
            epochs=epochs,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            temperature=float(cfg.get("distill_temp", 100.0)),
        )
    elif args.mode == "backdoor":
        model = build_model(num_classes=len(classes), small_input=small_input)
        model = train_backdoor_model(
            model,
            train_loader,
            device=device,
            epochs=epochs,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            poison_rate=float(cfg.get("backdoor_poison_rate", 0.08)),
            target_label=int(cfg.get("backdoor_target_label", 0)),
            patch_size=int(cfg.get("backdoor_patch_size", 4)),
        )

    torch.save(model.state_dict(), out_path)
    print(f"Saved checkpoint: {out_path}", flush=True)


if __name__ == "__main__":
    main()

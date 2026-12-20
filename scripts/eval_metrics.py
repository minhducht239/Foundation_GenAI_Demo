import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.attacks import bim_attack, deepfool_attack_single, fgsm_attack, pgd_attack
from src.data import get_dataloaders
from src.defenses import detect_by_feature_squeezing, feature_squeeze_bit_depth
from src.models import build_model


def load_ckpt(model, path, device):
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()


@torch.no_grad()
def predict_batch(model, images, device):
    logits = model(images.to(device))
    probs = F.softmax(logits, dim=1)
    return probs.argmax(dim=1), probs.max(dim=1).values


def eval_attack_suite(model, loader, device, cfg, tag):
    eps = float(cfg.get("eps", 8 / 255))
    alpha = float(cfg.get("alpha", 2 / 255))
    steps = int(cfg.get("pgd_steps", 10))
    bits = int(cfg.get("bit_depth", 4))
    df_iter = int(cfg.get("deepfool_max_iter", 20))

    attack_specs = {
        "Clean": None,
        "FGSM": lambda m, x, y: fgsm_attack(m, x, y, eps=eps),
        "BIM": lambda m, x, y: bim_attack(m, x, y, eps=eps, alpha=alpha, steps=steps),
        "PGD": lambda m, x, y: pgd_attack(m, x, y, eps=eps, alpha=alpha, steps=steps),
    }

    # Tính Clean Acc trước làm mốc cho ASR và Accuracy Drop
    clean_correct, clean_total = 0, 0
    clean_preds_all, labels_all = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred, _ = predict_batch(model, x, device)
        clean_preds_all.append(pred.cpu())
        labels_all.append(y.cpu())
        clean_correct += (pred == y).sum().item()
        clean_total += y.size(0)
    clean_acc = 100.0 * clean_correct / clean_total
    clean_preds_all = torch.cat(clean_preds_all)
    labels_all = torch.cat(labels_all)

    rows = []
    for name, atk_fn in attack_specs.items():
        correct, total = 0, 0
        fooled_from_clean, eligible_clean = 0, 0
        linf_vals, l2_vals = [], []

        for x, y in loader:
            x, y = x.to(device), y.to(device)
            clean_pred, _ = predict_batch(model, x, device)

            if atk_fn is None:
                x_eval = x
            else:
                x_eval = atk_fn(model, x, y)
                delta = (x_eval - x).detach().cpu()
                linf_vals.append(delta.abs().amax(dim=(1, 2, 3)).numpy())
                l2_vals.append(delta.flatten(1).norm(p=2, dim=1).numpy())

            pred, _ = predict_batch(model, x_eval, device)
            correct += (pred == y).sum().item()
            total += y.size(0)

            if atk_fn is not None:
                mask = (clean_pred == y)
                eligible_clean += mask.sum().item()
                fooled_from_clean += ((pred != y) & mask).sum().item()

        acc = 100.0 * correct / total
        asr = (100.0 * fooled_from_clean / eligible_clean) if eligible_clean > 0 else 0.0
        rows.append({
            "model": tag,
            "attack": name,
            "acc_pct": round(acc, 2),
            "drop_vs_clean_pct": round(clean_acc - acc, 2) if atk_fn else 0.0,
            "asr_pct": round(asr, 2) if atk_fn else 0.0,
            "mean_linf": round(float(np.concatenate(linf_vals).mean()), 5) if linf_vals else 0.0,
            "mean_l2": round(float(np.concatenate(l2_vals).mean()), 4) if l2_vals else 0.0,
        })

    # DeepFool trên subset nhỏ (tối đa 100 ảnh) vì tối ưu từng mẫu
    df_correct, df_fooled, df_elig, df_l2, df_linf = 0, 0, 0, [], []
    count = 0
    for x, y in loader:
        for i in range(x.size(0)):
            if count >= 100:
                break
            xi, yi = x[i].to(device), y[i].item()
            clean_pred, _ = predict_batch(model, xi.unsqueeze(0), device)
            x_df = deepfool_attack_single(model, xi, max_iter=df_iter, num_classes=model.fc.out_features)
            pred_df, _ = predict_batch(model, x_df.unsqueeze(0), device)

            df_correct += int(pred_df.item() == yi)
            if clean_pred.item() == yi:
                df_elig += 1
                df_fooled += int(pred_df.item() != yi)
            delta = (x_df - xi).detach().cpu()
            df_linf.append(delta.abs().max().item())
            df_l2.append(delta.norm(p=2).item())
            count += 1
        if count >= 100:
            break

    df_acc = 100.0 * df_correct / max(count, 1)
    df_asr = 100.0 * df_fooled / max(df_elig, 1)
    rows.append({
        "model": tag,
        "attack": f"DeepFool(n={count})",
        "acc_pct": round(df_acc, 2),
        "drop_vs_clean_pct": round(clean_acc - df_acc, 2),
        "asr_pct": round(df_asr, 2),
        "mean_linf": round(float(np.mean(df_linf)), 5),
        "mean_l2": round(float(np.mean(df_l2)), 4),
    })
    return pd.DataFrame(rows)


def eval_detector_metrics(model, loader, device, cfg):
    eps = float(cfg.get("eps", 8 / 255))
    alpha = float(cfg.get("alpha", 2 / 255))
    steps = int(cfg.get("pgd_steps", 10))
    bits = int(cfg.get("bit_depth", 4))
    thr = float(cfg.get("detect_threshold", 0.35))

    y_true, y_pred, scores = [], [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        x_adv = pgd_attack(model, x, y, eps=eps, alpha=alpha, steps=steps)

        det_clean, diff_clean = detect_by_feature_squeezing(model, x, threshold=thr, bits=bits)
        det_adv, diff_adv = detect_by_feature_squeezing(model, x_adv, threshold=thr, bits=bits)

        y_true.extend([0] * x.size(0) + [1] * x.size(0))
        y_pred.extend(det_clean.cpu().numpy().astype(int).tolist() + det_adv.cpu().numpy().astype(int).tolist())
        scores.extend(diff_clean.cpu().numpy().tolist() + diff_adv.cpu().numpy().tolist())

    tn = sum((t == 0 and p == 0) for t, p in zip(y_true, y_pred))
    fp = sum((t == 0 and p == 1) for t, p in zip(y_true, y_pred))
    fpr = fp / max(fp + tn, 1)
    return {
        "threshold": thr,
        "tpr_recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "fpr": round(fpr, 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_true, scores), 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    import yaml
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_loader, _, classes = get_dataloaders(cfg)
    small_input = cfg.get("dataset", "cifar10").lower() == "cifar10" or cfg.get("image_size", 64) <= 64
    ckpt_dir = Path(cfg.get("checkpoint_dir", "checkpoints"))
    out_dir = Path(cfg.get("output_dir", "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    dfs = []
    std_path = ckpt_dir / "std_model.pt"
    at_path = ckpt_dir / "pgd_at_model.pt"

    std_model = None
    if std_path.exists():
        std_model = load_ckpt(build_model(len(classes), small_input), std_path, device)
        dfs.append(eval_attack_suite(std_model, test_loader, device, cfg, "Standard"))
    if at_path.exists():
        at_model = load_ckpt(build_model(len(classes), small_input), at_path, device)
        dfs.append(eval_attack_suite(at_model, test_loader, device, cfg, "PGD-AT"))

    df_all = pd.concat(dfs, ignore_index=True)
    print(df_all.to_string(index=False))
    df_all.to_csv(out_dir / "attack_metrics.csv", index=False)

    if std_model is not None:
        det_metrics = eval_detector_metrics(std_model, test_loader, device, cfg)
        print("\nFeature Squeezing Detector metrics:", det_metrics)
        with open(out_dir / "detector_metrics.json", "w", encoding="utf-8") as f:
            json.dump(det_metrics, f, indent=2)


if __name__ == "__main__":
    main()

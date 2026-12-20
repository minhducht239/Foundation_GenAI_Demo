import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

# Tương thích cả khi chạy bằng file .py lẫn dán trực tiếp vào cell Colab/Jupyter
try:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
except NameError:
    PROJECT_ROOT = Path.cwd()
    if not (PROJECT_ROOT / "src").exists() and (PROJECT_ROOT.parent / "src").exists():
        PROJECT_ROOT = PROJECT_ROOT.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.attacks import bim_attack, deepfool_attack_single, fgsm_attack, pgd_attack
from src.data import get_dataloaders
from src.defenses import detect_by_feature_squeezing
from src.models import build_model


def load_ckpt(model, path, device):
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()


@torch.no_grad()
def predict_batch(model, images, device):
    logits = model(images.to(device))
    probs = F.softmax(logits, dim=1)
    return probs.argmax(dim=1), probs.max(dim=1).values


def compute_detector_metrics(model, x_clean, x_adv, threshold, bits):
    """Tính TPR, FPR, Precision, F1, ROC-AUC của Feature Squeezing Detector cho 1 cặp (clean, adv)."""
    det_clean, diff_clean = detect_by_feature_squeezing(model, x_clean, threshold=threshold, bits=bits)
    det_adv, diff_adv = detect_by_feature_squeezing(model, x_adv, threshold=threshold, bits=bits)

    y_true = np.array([0] * x_clean.size(0) + [1] * x_adv.size(0))
    y_pred = np.concatenate([
        det_clean.cpu().numpy().astype(int),
        det_adv.cpu().numpy().astype(int),
    ])
    scores = np.concatenate([
        diff_clean.cpu().numpy(),
        diff_adv.cpu().numpy(),
    ])

    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fpr = fp / max(fp + tn, 1)

    return {
        "det_tpr": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "det_fpr": round(float(fpr), 4),
        "det_precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "det_f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "det_auc": round(float(roc_auc_score(y_true, scores)), 4),
    }


def eval_attack_suite(model, loader, device, cfg, tag, df_limit=100):
    eps = float(cfg.get("eps", 8 / 255))
    alpha = float(cfg.get("alpha", 2 / 255))
    steps = int(cfg.get("pgd_steps", 10))
    bits = int(cfg.get("bit_depth", 4))
    thr = float(cfg.get("detect_threshold", 0.35))
    df_iter = int(cfg.get("deepfool_max_iter", 20))

    all_x = torch.cat([x for x, _ in loader], dim=0).to(device)
    all_y = torch.cat([y for _, y in loader], dim=0).to(device)

    clean_pred_all, _ = predict_batch(model, all_x, device)
    clean_acc_all = 100.0 * (clean_pred_all == all_y).float().mean().item()

    rows = [
        {
            "model": tag,
            "attack": "Clean",
            "n": int(all_y.size(0)),
            "clean_acc_pct": round(clean_acc_all, 2),
            "acc_pct": round(clean_acc_all, 2),
            "drop_vs_clean_pct": 0.0,
            "asr_pct": 0.0,
            "mean_linf": 0.0,
            "mean_l2": 0.0,
            "det_tpr": None,
            "det_fpr": None,
            "det_precision": None,
            "det_f1": None,
            "det_auc": None,
            "time_s": 0.0,
        }
    ]

    batch_attacks = {
        "FGSM": lambda m, x, y: fgsm_attack(m, x, y, eps=eps),
        "BIM": lambda m, x, y: bim_attack(m, x, y, eps=eps, alpha=alpha, steps=steps),
        "PGD": lambda m, x, y: pgd_attack(m, x, y, eps=eps, alpha=alpha, steps=steps),
    }

    pgd_det_summary = None

    for name, atk_fn in batch_attacks.items():
        t0 = time.perf_counter()
        adv_chunks = []
        for i in range(0, all_x.size(0), 64):
            adv_chunks.append(atk_fn(model, all_x[i:i + 64], all_y[i:i + 64]))
        x_adv = torch.cat(adv_chunks, dim=0)
        elapsed_s = time.perf_counter() - t0

        adv_pred, _ = predict_batch(model, x_adv, device)
        acc = 100.0 * (adv_pred == all_y).float().mean().item()
        mask = (clean_pred_all == all_y)
        asr = 100.0 * ((adv_pred != all_y) & mask).sum().item() / max(mask.sum().item(), 1)

        delta = (x_adv - all_x).detach().cpu()
        mean_linf = float(delta.abs().amax(dim=(1, 2, 3)).mean().item())
        mean_l2 = float(delta.flatten(1).norm(p=2, dim=1).mean().item())

        det_m = compute_detector_metrics(model, all_x, x_adv, threshold=thr, bits=bits)
        if name == "PGD":
            pgd_det_summary = {
                "threshold": thr,
                "tpr_recall": det_m["det_tpr"],
                "fpr": det_m["det_fpr"],
                "precision": det_m["det_precision"],
                "f1": det_m["det_f1"],
                "roc_auc": float(det_m["det_auc"]),
            }

        rows.append({
            "model": tag,
            "attack": name,
            "n": int(all_y.size(0)),
            "clean_acc_pct": round(clean_acc_all, 2),
            "acc_pct": round(acc, 2),
            "drop_vs_clean_pct": round(clean_acc_all - acc, 2),
            "asr_pct": round(asr, 2),
            "mean_linf": round(mean_linf, 5),
            "mean_l2": round(mean_l2, 4),
            **det_m,
            "time_s": round(elapsed_s, 1),
        })

    # DeepFool trên subset nhỏ (tối đa df_limit ảnh) vì tối ưu từng mẫu
    n_df = min(df_limit, all_x.size(0))
    t0 = time.perf_counter()
    df_adv_list = []
    for i in range(n_df):
        df_adv_list.append(
            deepfool_attack_single(model, all_x[i], max_iter=df_iter, num_classes=model.fc.out_features)
        )
    x_df = torch.stack(df_adv_list, dim=0)
    elapsed_s = time.perf_counter() - t0

    df_clean_x = all_x[:n_df]
    df_y = all_y[:n_df]
    df_clean_pred = clean_pred_all[:n_df]
    df_pred, _ = predict_batch(model, x_df, device)

    df_clean_acc = 100.0 * (df_clean_pred == df_y).float().mean().item()
    df_acc = 100.0 * (df_pred == df_y).float().mean().item()
    df_mask = (df_clean_pred == df_y)
    df_asr = 100.0 * ((df_pred != df_y) & df_mask).sum().item() / max(df_mask.sum().item(), 1)

    df_delta = (x_df - df_clean_x).detach().cpu()
    df_linf = float(df_delta.abs().amax(dim=(1, 2, 3)).mean().item())
    df_l2 = float(df_delta.flatten(1).norm(p=2, dim=1).mean().item())

    df_det_m = compute_detector_metrics(model, df_clean_x, x_df, threshold=thr, bits=bits)
    rows.append({
        "model": tag,
        "attack": f"DeepFool(n={n_df})",
        "n": n_df,
        "clean_acc_pct": round(df_clean_acc, 2),
        "acc_pct": round(df_acc, 2),
        "drop_vs_clean_pct": round(df_clean_acc - df_acc, 2),
        "asr_pct": round(df_asr, 2),
        "mean_linf": round(df_linf, 5),
        "mean_l2": round(df_l2, 4),
        **df_det_m,
        "time_s": round(elapsed_s, 1),
    })

    return pd.DataFrame(rows), pgd_det_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default.yaml"))
    parser.add_argument("--deepfool-limit", type=int, default=100)
    args, _ = parser.parse_known_args()  # parse_known_args để không lỗi trong Colab/Jupyter

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_loader, _, classes = get_dataloaders(cfg)
    small_input = cfg.get("dataset", "cifar10").lower() == "cifar10" or cfg.get("image_size", 64) <= 64
    ckpt_dir = PROJECT_ROOT / cfg.get("checkpoint_dir", "checkpoints")
    out_dir = PROJECT_ROOT / cfg.get("output_dir", "outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    dfs = []
    std_path = ckpt_dir / "std_model.pt"
    at_path = ckpt_dir / "pgd_at_model.pt"

    std_det_metrics = None
    if std_path.exists():
        std_model = load_ckpt(build_model(len(classes), small_input), std_path, device)
        df_std, std_det_metrics = eval_attack_suite(
            std_model, test_loader, device, cfg, "Standard", df_limit=args.deepfool_limit
        )
        dfs.append(df_std)

    if at_path.exists():
        at_model = load_ckpt(build_model(len(classes), small_input), at_path, device)
        df_at, _ = eval_attack_suite(
            at_model, test_loader, device, cfg, "PGD-AT", df_limit=args.deepfool_limit
        )
        dfs.append(df_at)

    df_all = pd.concat(dfs, ignore_index=True)
    print(df_all.to_string(index=False))
    df_all.to_csv(out_dir / "attack_metrics.csv", index=False)

    if std_det_metrics is not None:
        print("\nFeature Squeezing Detector metrics (Standard, PGD):", std_det_metrics)
        with open(out_dir / "detector_metrics.json", "w", encoding="utf-8") as f:
            json.dump(std_det_metrics, f, indent=2)


if __name__ == "__main__":
    main()

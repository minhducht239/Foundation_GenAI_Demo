"""
Demo SOTA 1 (CV — Croce et al. ICML 2020 / NeurIPS 2021 & Wang et al. ICML 2023):
So sánh chuẩn hóa trên CIFAR-10 (L_inf, eps = 8/255) dưới Clean, PGD-10 và AutoAttack:
  1. Standard (RobustBench WRN-28-10 — không phòng thủ)
  2. PGD-AT (Nhóm 10 — ResNet-18 tự train 10 epochs nếu có checkpoints/pgd_at_model.pt)
  3. Wang2023Better_WRN-28-10 (SOTA Diffusion-AT tải từ RobustBench Model Zoo)

Xuất:
  - outputs/sota_robustbench_metrics.csv
  - outputs/sota_robustbench_demo.png (nửa trên: biểu đồ so sánh số liệu; nửa dưới: output trực quan cùng 1 ảnh)
"""

import argparse
from pathlib import Path
import sys
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.attacks import pgd_attack
from src.attacks_extra import compute_imperceptibility_metrics
from src.data import CIFAR10_CLASSES
from src.models import build_model


def check_dependencies():
    try:
        import robustbench  # noqa: F401
        import autoattack  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "Thiếu thư viện `robustbench` hoặc `autoattack`.\n"
            "Hãy cài trước trên Colab/Local bằng lệnh:\n"
            "  pip install -q git+https://github.com/RobustBench/robustbench.git"
        ) from exc


@torch.no_grad()
def predict_batch(model, x, device, bs=50):
    model.eval()
    preds, probs_all = [], []
    for i in range(0, x.size(0), bs):
        logits = model(x[i:i + bs].to(device))
        probs = F.softmax(logits, dim=1)
        preds.append(probs.argmax(dim=1).cpu())
        probs_all.append(probs.cpu())
    return torch.cat(preds, dim=0), torch.cat(probs_all, dim=0)


def run_pgd_batch(model, x, y, eps, alpha, steps, device, bs=50):
    chunks = []
    for i in range(0, x.size(0), bs):
        chunks.append(pgd_attack(model, x[i:i + bs].to(device), y[i:i + bs].to(device), eps=eps, alpha=alpha, steps=steps).cpu())
    return torch.cat(chunks, dim=0)


def main():
    parser = argparse.ArgumentParser(description="SOTA RobustBench + AutoAttack Demo (CIFAR-10)")
    parser.add_argument("--n-examples", type=int, default=100, help="Số ảnh test CIFAR-10 đánh giá (100-200 nhanh trên Colab T4)")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--eps", type=float, default=8 / 255)
    parser.add_argument("--aa-version", choices=["standard", "fast"], default="standard", help="standard=4 attacks (chuẩn RobustBench), fast=apgd-ce+apgd-dlr")
    parser.add_argument("--pgd-at-ckpt", type=str, default=str(PROJECT_ROOT / "checkpoints" / "pgd_at_model.pt"))
    parser.add_argument("--data-dir", type=str, default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--model-dir", type=str, default=str(PROJECT_ROOT / "checkpoints" / "robustbench"))
    args = parser.parse_args()

    check_dependencies()
    from autoattack import AutoAttack
    from robustbench.data import load_cifar10
    from robustbench.utils import load_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.model_dir).mkdir(parents=True, exist_ok=True)

    print(f"[RobustBench + AutoAttack] Device={device} | n={args.n_examples} | eps={args.eps*255:.0f}/255 | AA={args.aa_version}")
    x_test, y_test = load_cifar10(n_examples=args.n_examples, data_dir=args.data_dir)

    # Danh sách các mô hình so sánh
    model_specs = [
        ("Standard (RB WRN-28-10)", "robustbench", "Standard"),
    ]
    pgd_at_path = Path(args.pgd_at_ckpt)
    if pgd_at_path.exists():
        model_specs.append(("PGD-AT (Nhóm 10, 10 ep)", "local", str(pgd_at_path)))
    else:
        print(f"[Note] Không thấy {pgd_at_path}, bỏ qua PGD-AT local và so sánh Standard vs SOTA Diffusion-AT.")
    model_specs.append(("Wang2023Better (SOTA DAT)", "robustbench", "Wang2023Better_WRN-28-10"))

    rows = []
    aa_adv_by_model = {}
    aa_probs_by_model = {}
    clean_probs_by_model = {}

    for label_name, source, spec in model_specs:
        print(f"\n>>> Loading model: {label_name} ({spec})...")
        if source == "robustbench":
            model = load_model(
                model_name=spec,
                dataset="cifar10",
                threat_model="Linf",
                model_dir=args.model_dir,
            ).to(device).eval()
        else:
            model = build_model(num_classes=10, small_input=True)
            model.load_state_dict(torch.load(spec, map_location=device))
            model = model.to(device).eval()

        # 1. Clean
        clean_preds, clean_probs = predict_batch(model, x_test, device, bs=args.batch_size)
        clean_acc = 100.0 * (clean_preds == y_test).float().mean().item()
        clean_probs_by_model[label_name] = clean_probs
        rows.append({
            "model": label_name,
            "attack": "Clean",
            "n": args.n_examples,
            "clean_acc_pct": round(clean_acc, 2),
            "robust_acc_pct": round(clean_acc, 2),
            "asr_pct": 0.0,
            "mean_linf": 0.0,
            "mean_l2": 0.0,
            "ssim": 1.0,
            "time_s": 0.0,
        })

        # 2. PGD-10 (tấn công lặp cố định cơ bản)
        t0 = time.perf_counter()
        x_pgd = run_pgd_batch(model, x_test, y_test, eps=args.eps, alpha=2 / 255, steps=10, device=device, bs=args.batch_size)
        t_pgd = time.perf_counter() - t0
        pgd_preds, _ = predict_batch(model, x_pgd, device, bs=args.batch_size)
        pgd_acc = 100.0 * (pgd_preds == y_test).float().mean().item()
        mask = (clean_preds == y_test)
        pgd_asr = 100.0 * ((pgd_preds != y_test) & mask).sum().item() / max(mask.sum().item(), 1)
        imp_pgd = compute_imperceptibility_metrics(x_test, x_pgd)
        rows.append({
            "model": label_name,
            "attack": "PGD-10",
            "n": args.n_examples,
            "clean_acc_pct": round(clean_acc, 2),
            "robust_acc_pct": round(pgd_acc, 2),
            "asr_pct": round(pgd_asr, 2),
            "mean_linf": imp_pgd["mean_linf"],
            "mean_l2": imp_pgd["mean_l2"],
            "ssim": imp_pgd["ssim"],
            "time_s": round(t_pgd, 1),
        })

        # 3. AutoAttack (chuẩn RobustBench)
        t0 = time.perf_counter()
        if args.aa_version == "fast":
            adversary = AutoAttack(
                model, norm="Linf", eps=args.eps, device=device, version="custom",
                attacks_to_run=["apgd-ce", "apgd-dlr"], verbose=False,
            )
        else:
            adversary = AutoAttack(model, norm="Linf", eps=args.eps, device=device, version="standard", verbose=False)
        x_aa = adversary.run_standard_evaluation(x_test.to(device), y_test.to(device), bs=args.batch_size).cpu()
        t_aa = time.perf_counter() - t0

        aa_preds, aa_probs = predict_batch(model, x_aa, device, bs=args.batch_size)
        aa_acc = 100.0 * (aa_preds == y_test).float().mean().item()
        aa_asr = 100.0 * ((aa_preds != y_test) & mask).sum().item() / max(mask.sum().item(), 1)
        imp_aa = compute_imperceptibility_metrics(x_test, x_aa)
        aa_adv_by_model[label_name] = x_aa
        aa_probs_by_model[label_name] = aa_probs

        rows.append({
            "model": label_name,
            "attack": f"AutoAttack ({args.aa_version})",
            "n": args.n_examples,
            "clean_acc_pct": round(clean_acc, 2),
            "robust_acc_pct": round(aa_acc, 2),
            "asr_pct": round(aa_asr, 2),
            "mean_linf": imp_aa["mean_linf"],
            "mean_l2": imp_aa["mean_l2"],
            "ssim": imp_aa["ssim"],
            "time_s": round(t_aa, 1),
        })
        print(f"   Clean={clean_acc:.2f}% | PGD-10={pgd_acc:.2f}% | AutoAttack={aa_acc:.2f}% (t={t_aa:.1f}s)")

        # Giải phóng VRAM giữa các mô hình
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    print("\n=== SOTA ROBUSTBENCH + AUTOATTACK METRICS ===")
    print(df.to_string(index=False))
    csv_path = out_dir / "sota_robustbench_metrics.csv"
    df.to_csv(csv_path, index=False)

    # Chọn 1 mẫu trực quan: Standard bị AutoAttack đánh sai, còn SOTA Wang2023Better vẫn đoán đúng!
    std_key = model_specs[0][0]
    sota_key = model_specs[-1][0]
    sample_idx = 0
    for i in range(args.n_examples):
        y_i = int(y_test[i].item())
        std_c = int(clean_probs_by_model[std_key][i].argmax().item())
        std_a = int(aa_probs_by_model[std_key][i].argmax().item())
        sota_a = int(aa_probs_by_model[sota_key][i].argmax().item())
        if std_c == y_i and std_a != y_i and sota_a == y_i:
            sample_idx = i
            break

    # Vẽ hình kết hợp (Nửa trên: biểu đồ cột nhóm; Nửa dưới: 1 mẫu đối chứng trực quan)
    fig = plt.figure(figsize=(14, 8.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0])
    fig.suptitle(
        f"SOTA CV Benchmark: RobustBench + AutoAttack (CIFAR-10, eps=8/255, n={args.n_examples})",
        fontsize=13,
        fontweight="bold",
    )

    # Nửa trên: Grouped Bar Chart
    ax_bar = fig.add_subplot(gs[0, :])
    model_names = [m[0] for m in model_specs]
    atk_labels = ["Clean", "PGD-10", f"AutoAttack ({args.aa_version})"]
    x_pos = np.arange(len(model_names))
    width = 0.24
    colors = ["#22c55e", "#f59e0b", "#ef4444"]

    for j, atk in enumerate(atk_labels):
        vals = [float(df[(df["model"] == m) & (df["attack"] == atk)]["robust_acc_pct"].iloc[0]) for m in model_names]
        bars = ax_bar.bar(x_pos + (j - 1) * width, vals, width, label=atk, color=colors[j])
        for b, v in zip(bars, vals):
            ax_bar.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9.5)

    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(model_names, fontsize=10.5, fontweight="bold")
    ax_bar.set_ylim(0, 110)
    ax_bar.set_ylabel("Classification Accuracy (%)")
    ax_bar.set_title("Clean vs PGD-10 vs AutoAttack Accuracy (PGD-10 overestimates robustness vs AutoAttack)", fontsize=10.5)
    ax_bar.legend(loc="upper left", frameon=True)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.4)

    # Nửa dưới: Mẫu trực quan sample_idx
    true_y = int(y_test[sample_idx].item())
    x_orig = x_test[sample_idx]
    x_aa_std = aa_adv_by_model[std_key][sample_idx]
    x_aa_sota = aa_adv_by_model[sota_key][sample_idx]

    def fmt_prob(probs_tensor):
        p = probs_tensor[sample_idx]
        k = int(p.argmax().item())
        return f"{CIFAR10_CLASSES[k]} ({p[k].item()*100:.1f}%)"

    imp_std_s = compute_imperceptibility_metrics(x_orig, x_aa_std)
    imp_sota_s = compute_imperceptibility_metrics(x_orig, x_aa_sota)

    panels = [
        (x_orig, f"Clean Sample #{sample_idx}\nTrue: {CIFAR10_CLASSES[true_y]}\nStandard: {fmt_prob(clean_probs_by_model[std_key])}"),
        (x_aa_std, f"AutoAttack on Standard\nPred: {fmt_prob(aa_probs_by_model[std_key])} [FOOLED]\nL2={imp_std_s['mean_l2']:.2f} | SSIM={imp_std_s['ssim']:.3f}"),
        (torch.clamp((x_aa_std - x_orig) * 10 + 0.5, 0, 1), f"Perturbation Noise (x10)\nL_inf={imp_std_s['mean_linf']:.4f}\nPSNR={imp_std_s['psnr_db']:.1f} dB"),
        (x_aa_sota, f"AutoAttack on Wang2023Better\nPred: {fmt_prob(aa_probs_by_model[sota_key])} [ROBUST]\nL2={imp_sota_s['mean_l2']:.2f} | SSIM={imp_sota_s['ssim']:.3f}"),
    ]

    for col, (img_t, title) in enumerate(panels):
        ax = fig.add_subplot(gs[1, col])
        ax.imshow(img_t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy())
        ax.set_title(title, fontsize=9.2, fontweight="bold")
        ax.axis("off")

    plt.tight_layout()
    fig_path = out_dir / "sota_robustbench_demo.png"
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {csv_path}\nSaved: {fig_path}")


if __name__ == "__main__":
    main()

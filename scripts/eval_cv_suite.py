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

try:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
except NameError:
    PROJECT_ROOT = Path.cwd()
    if not (PROJECT_ROOT / "src").exists() and (PROJECT_ROOT.parent / "src").exists():
        PROJECT_ROOT = PROJECT_ROOT.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.attacks import bim_attack, fgsm_attack, pgd_attack
from src.attacks_extra import (
    apply_backdoor_trigger,
    compute_imperceptibility_metrics,
    compute_uap,
    cw_l2_attack,
    fgsm_softmax_attack,
    geometric_attack,
    square_attack,
    transfer_attack,
)
from src.data import get_dataloaders
from src.defenses import (
    DefenseInDepthPipeline,
    calibrate_detector_threshold,
    detect_by_feature_squeezing,
    feature_squeeze_bit_depth,
    random_resize_pad,
    randomized_smoothing_certify,
)
from src.models import build_model
from src.visualize import visualize_backdoor_demo


def load_ckpt(model, path, device):
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()


@torch.no_grad()
def predict_batch(model, images, device, purify_fn=None):
    x = images.to(device)
    if purify_fn is not None:
        x = purify_fn(x)
    logits = model(x)
    probs = F.softmax(logits, dim=1)
    return probs.argmax(dim=1), probs.max(dim=1).values


def detector_eval(model, x_clean, x_adv, threshold, bits, use_median=True, use_blur=False):
    det_c, s_c = detect_by_feature_squeezing(
        model, x_clean, threshold=threshold, bits=bits, use_median=use_median, use_blur=use_blur
    )
    det_a, s_a = detect_by_feature_squeezing(
        model, x_adv, threshold=threshold, bits=bits, use_median=use_median, use_blur=use_blur
    )
    y_true = np.array([0] * len(x_clean) + [1] * len(x_adv))
    y_pred = np.concatenate([det_c.cpu().numpy().astype(int), det_a.cpu().numpy().astype(int)])
    scores = np.concatenate([s_c.cpu().numpy(), s_a.cpu().numpy()])
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    return {
        "threshold": round(float(threshold), 4),
        "tpr": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "fpr": round(float(fp / max(fp + tn, 1)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Comprehensive CV Adversarial Suite (Hướng 1)")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default.yaml"))
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--cw-limit", type=int, default=64)
    parser.add_argument("--square-limit", type=int, default=32)
    parser.add_argument("--certify-limit", type=int, default=15)
    args, _ = parser.parse_known_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.eval_limit is not None:
        cfg["eval_limit"] = args.eval_limit

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_loader, _, classes = get_dataloaders(cfg)
    small_input = cfg.get("dataset", "cifar10").lower() == "cifar10" or cfg.get("image_size", 64) <= 64

    ckpt_dir = PROJECT_ROOT / cfg.get("checkpoint_dir", "checkpoints")
    out_dir = PROJECT_ROOT / cfg.get("output_dir", "outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    models = {}
    for key in ["std", "pgd_at", "distilled", "backdoor"]:
        p = ckpt_dir / f"{key}_model.pt"
        if p.exists():
            models[key] = load_ckpt(build_model(len(classes), small_input), p, device)
    if "std" not in models:
        raise FileNotFoundError(f"Không tìm thấy {ckpt_dir / 'std_model.pt'}. Hãy chạy scripts/train.py --mode std trước.")

    all_x = torch.cat([x for x, _ in test_loader], dim=0).to(device)
    all_y = torch.cat([y for _, y in test_loader], dim=0).to(device)

    eps = float(cfg.get("eps", 8 / 255))
    alpha = float(cfg.get("alpha", 2 / 255))
    steps = int(cfg.get("pgd_steps", 10))
    bits = int(cfg.get("bit_depth", 4))
    target_fpr = float(cfg.get("detect_target_fpr", 0.05))
    bd_target = int(cfg.get("backdoor_target_label", 0))
    bd_patch = int(cfg.get("backdoor_patch_size", 4))

    summary = {"device": str(device), "eval_samples": int(len(all_y)), "loaded_models": list(models.keys())}
    rows = []

    std_model = models["std"]
    # Hiệu chuẩn ngưỡng Feature Squeezing trên nửa đầu ảnh sạch (không rò rỉ)
    cal_n = max(20, len(all_x) // 4)
    cal_thr_std = calibrate_detector_threshold(
        std_model, all_x[:cal_n], target_fpr=target_fpr, bits=bits, use_median=True, use_blur=False
    )
    print(f"[Calibrated Feature Squeezing] Standard threshold (target FPR={target_fpr*100:.0f}%): {cal_thr_std:.4f}")

    # 1. Đánh giá các nhóm tấn công trên Standard + Imperceptibility (L0/L2/Linf/PSNR/SSIM)
    clean_pred_std, _ = predict_batch(std_model, all_x, device)
    clean_acc_std = 100.0 * (clean_pred_std == all_y).float().mean().item()

    def record_row(section, model_name, attack_name, target_m, xc, y_true, x_adv, elapsed_s, targeted_cls=None, extra=None):
        c_pred, _ = predict_batch(target_m, xc, device)
        a_pred, _ = predict_batch(target_m, x_adv, device)
        c_acc = 100.0 * (c_pred == y_true).float().mean().item()
        a_acc = 100.0 * (a_pred == y_true).float().mean().item()
        if targeted_cls is not None:
            mask = (y_true != targeted_cls)
            asr = 100.0 * ((a_pred == targeted_cls) & mask).sum().item() / max(mask.sum().item(), 1)
        else:
            mask = (c_pred == y_true)
            asr = 100.0 * ((a_pred != y_true) & mask).sum().item() / max(mask.sum().item(), 1)
        imp = compute_imperceptibility_metrics(xc, x_adv)
        row = {
            "section": section,
            "model": model_name,
            "attack": attack_name,
            "n": int(len(y_true)),
            "clean_acc_pct": round(c_acc, 2),
            "adv_acc_pct": round(a_acc, 2),
            "asr_pct": round(asr, 2),
            **imp,
            "time_s": round(elapsed_s, 2),
        }
        if extra:
            row.update(extra)
        rows.append(row)
        return row

    print("\n=== 1. CV ATTACKS (WHITE-BOX, TARGETED, BLACK-BOX, GEOMETRIC) ===")
    # FGSM, PGD Untargeted
    t0 = time.perf_counter()
    adv_fgsm = fgsm_attack(std_model, all_x, all_y, eps=eps)
    record_row("evasion", "Standard", "FGSM (Untargeted)", std_model, all_x, all_y, adv_fgsm, time.perf_counter() - t0)

    t0 = time.perf_counter()
    adv_pgd = pgd_attack(std_model, all_x, all_y, eps=eps, alpha=alpha, steps=steps)
    record_row("evasion", "Standard", "PGD (Untargeted)", std_model, all_x, all_y, adv_pgd, time.perf_counter() - t0)

    # Targeted PGD -> class 0 (airplane)
    t_labels = torch.full_like(all_y, bd_target)
    t0 = time.perf_counter()
    adv_pgd_t = pgd_attack(std_model, all_x, t_labels, eps=eps, alpha=alpha, steps=steps, targeted=True)
    record_row(
        "evasion", "Standard", f"PGD (Targeted -> {classes[bd_target]})",
        std_model, all_x, all_y, adv_pgd_t, time.perf_counter() - t0, targeted_cls=bd_target
    )

    # C&W L2 Untargeted & Targeted
    n_cw = min(args.cw_limit, len(all_x))
    t0 = time.perf_counter()
    adv_cw = cw_l2_attack(std_model, all_x[:n_cw], all_y[:n_cw], c=1.0, steps=50, lr=0.01)
    record_row("evasion", "Standard", "C&W L2 (Untargeted)", std_model, all_x[:n_cw], all_y[:n_cw], adv_cw, time.perf_counter() - t0)

    # Score-based Black-box: Square Attack
    n_sq = min(args.square_limit, len(all_x))
    t0 = time.perf_counter()
    adv_sq, queries = square_attack(
        std_model, all_x[:n_sq], all_y[:n_sq], eps=eps, n_queries=int(cfg.get("square_queries", 200))
    )
    record_row(
        "blackbox", "Standard", "Square Attack (Black-box)",
        std_model, all_x[:n_sq], all_y[:n_sq], adv_sq, time.perf_counter() - t0,
        extra={"avg_queries": round(float(queries.float().mean().item()), 1)},
    )

    # Geometric Attack
    t0 = time.perf_counter()
    adv_geo = geometric_attack(std_model, all_x[:n_cw], all_y[:n_cw], trials=20)
    record_row("geometric", "Standard", "Geometric (Rotate+Shift+Light)", std_model, all_x[:n_cw], all_y[:n_cw], adv_geo, time.perf_counter() - t0)

    # 2. So sánh Feature Squeezing Detector: Bản CŨ (avg_pool 3x3 @ 0.35) vs Bản MỚI (Median + Bit4 @ Calibrated)
    print("\n=== 2. FEATURE SQUEEZING DETECTOR: OLD vs CALIBRATED ===")
    eval_slice_c = all_x[cal_n:]
    eval_slice_a = adv_pgd[cal_n:]
    det_old = detector_eval(std_model, eval_slice_c, eval_slice_a, threshold=0.35, bits=bits, use_median=False, use_blur=True)
    det_new = detector_eval(std_model, eval_slice_c, eval_slice_a, threshold=cal_thr_std, bits=bits, use_median=True, use_blur=False)
    summary["detector_comparison_pgd"] = {"old_avgpool_thr035": det_old, "new_median_calibrated": det_new}
    print(" - OLD (avg_pool 3x3, thr=0.35):", det_old)
    print(" - NEW (bit4+median, calibrated):", det_new)

    # 3. Breaking Gradient Masking (Defensive Distillation T=100) — Slide 37-38
    if "distilled" in models:
        print("\n=== 3. BREAKING GRADIENT MASKING (DEFENSIVE DISTILLATION T=100) ===")
        dist_m = models["distilled"]
        t0 = time.perf_counter()
        adv_fgsm_sm_std = fgsm_softmax_attack(std_model, all_x[:n_cw], all_y[:n_cw], eps=eps)
        r1 = record_row("gradient_masking", "Standard", "FGSM-Softmax", std_model, all_x[:n_cw], all_y[:n_cw], adv_fgsm_sm_std, time.perf_counter() - t0)

        t0 = time.perf_counter()
        adv_fgsm_sm_dist = fgsm_softmax_attack(dist_m, all_x[:n_cw], all_y[:n_cw], eps=eps)
        r2 = record_row("gradient_masking", "Distilled(T=100)", "FGSM-Softmax (Masked!)", dist_m, all_x[:n_cw], all_y[:n_cw], adv_fgsm_sm_dist, time.perf_counter() - t0)

        t0 = time.perf_counter()
        adv_cw_dist = cw_l2_attack(dist_m, all_x[:n_cw], all_y[:n_cw], c=1.0, steps=60, lr=0.01)
        r3 = record_row("gradient_masking", "Distilled(T=100)", "C&W L2 (Breaks Masking!)", dist_m, all_x[:n_cw], all_y[:n_cw], adv_cw_dist, time.perf_counter() - t0)

        t0 = time.perf_counter()
        adv_tr_dist = transfer_attack(std_model, all_x[:n_cw], all_y[:n_cw], pgd_attack, eps=eps, alpha=alpha, steps=steps)
        r4 = record_row("gradient_masking", "Distilled(T=100)", "Transfer PGD (Std->Dist)", dist_m, all_x[:n_cw], all_y[:n_cw], adv_tr_dist, time.perf_counter() - t0)

        summary["gradient_masking"] = {
            "std_fgsm_softmax_asr": r1["asr_pct"],
            "distilled_fgsm_softmax_asr": r2["asr_pct"],
            "distilled_cw_logits_asr": r3["asr_pct"],
            "distilled_transfer_pgd_asr": r4["asr_pct"],
        }

    # 4. Defense-in-Depth (Stage 2 PGD-AT + Stage 3 RandResizePad + Stage 5 Calibrated Detector) — Slide 58
    print("\n=== 4. DEFENSE-IN-DEPTH (STAGE 2 + STAGE 3 + STAGE 5) ===")
    did_results = []
    # 4a. Standard + RandResizePad
    pred_std_rrp, _ = predict_batch(std_model, adv_pgd, device, purify_fn=random_resize_pad)
    did_results.append({
        "defense": "Standard (No Defense)",
        "clean_acc_pct": round(clean_acc_std, 2),
        "pgd_acc_pct": round(100.0 * (predict_batch(std_model, adv_pgd, device)[0] == all_y).float().mean().item(), 2),
        "pgd_rejected_pct": 0.0,
        "pgd_protected_pct": round(100.0 * (predict_batch(std_model, adv_pgd, device)[0] == all_y).float().mean().item(), 2),
    })
    did_results.append({
        "defense": "Stage 3: Std + RandResizePad",
        "clean_acc_pct": round(100.0 * (predict_batch(std_model, all_x, device, purify_fn=random_resize_pad)[0] == all_y).float().mean().item(), 2),
        "pgd_acc_pct": round(100.0 * (pred_std_rrp == all_y).float().mean().item(), 2),
        "pgd_rejected_pct": 0.0,
        "pgd_protected_pct": round(100.0 * (pred_std_rrp == all_y).float().mean().item(), 2),
    })

    # 4b. Stage 3 + Stage 5 trên Standard
    pipe_std = DefenseInDepthPipeline(
        std_model, purify_fn=random_resize_pad, detect_threshold=cal_thr_std, bits=bits, use_median=True, purify_repeats=3
    )
    p_c, rej_c, _, _ = pipe_std.predict(eval_slice_c)
    p_a, rej_a, _, _ = pipe_std.predict(eval_slice_a)
    y_eval = all_y[cal_n:]
    did_results.append({
        "defense": "Stage 3+5: Std + RandResizePad + Detector",
        "clean_acc_pct": round(100.0 * ((p_c == y_eval) & (~rej_c)).float().mean().item(), 2),
        "pgd_acc_pct": round(100.0 * (p_a == y_eval).float().mean().item(), 2),
        "pgd_rejected_pct": round(100.0 * rej_a.float().mean().item(), 2),
        "pgd_protected_pct": round(100.0 * ((p_a == y_eval) | rej_a).float().mean().item(), 2),
    })

    if "pgd_at" in models:
        at_model = models["pgd_at"]
        cal_thr_at = calibrate_detector_threshold(
            at_model, all_x[:cal_n], target_fpr=target_fpr, bits=bits, use_median=True, use_blur=False
        )
        adv_pgd_at = pgd_attack(at_model, all_x, all_y, eps=eps, alpha=alpha, steps=steps)
        c_at = 100.0 * (predict_batch(at_model, all_x, device)[0] == all_y).float().mean().item()
        a_at = 100.0 * (predict_batch(at_model, adv_pgd_at, device)[0] == all_y).float().mean().item()
        did_results.append({
            "defense": "Stage 2: PGD-AT",
            "clean_acc_pct": round(c_at, 2),
            "pgd_acc_pct": round(a_at, 2),
            "pgd_rejected_pct": 0.0,
            "pgd_protected_pct": round(a_at, 2),
        })

        pipe_at = DefenseInDepthPipeline(
            at_model, purify_fn=random_resize_pad, detect_threshold=cal_thr_at, bits=bits, use_median=True, purify_repeats=3
        )
        p_c2, rej_c2, _, _ = pipe_at.predict(eval_slice_c)
        p_a2, rej_a2, _, _ = pipe_at.predict(adv_pgd_at[cal_n:])
        did_results.append({
            "defense": "Defense-in-Depth (Stage 2+3+5: PGD-AT+RRP+Det)",
            "clean_acc_pct": round(100.0 * ((p_c2 == y_eval) & (~rej_c2)).float().mean().item(), 2),
            "pgd_acc_pct": round(100.0 * (p_a2 == y_eval).float().mean().item(), 2),
            "pgd_rejected_pct": round(100.0 * rej_a2.float().mean().item(), 2),
            "pgd_protected_pct": round(100.0 * ((p_a2 == y_eval) | rej_a2).float().mean().item(), 2),
        })

    df_did = pd.DataFrame(did_results)
    print(df_did.to_string(index=False))
    summary["defense_in_depth"] = did_results

    # 5. Stage 1: Certified Defense (Randomized Smoothing)
    print("\n=== 5. STAGE 1: RANDOMIZED SMOOTHING CERTIFICATION ===")
    n_cert = min(args.certify_limit, len(all_x))
    sigma = float(cfg.get("smoothing_sigma", 0.12))
    n0 = int(cfg.get("smoothing_n0", 20))
    n_mc = int(cfg.get("smoothing_n", 100))
    cert_summary = {}
    for m_name in ["std", "pgd_at"]:
        if m_name not in models:
            continue
        radii, correct_cert, abstains = [], 0, 0
        for i in range(n_cert):
            res = randomized_smoothing_certify(models[m_name], all_x[i], sigma=sigma, n0=n0, n=n_mc)
            if res["abstained"]:
                abstains += 1
            else:
                radii.append(res["certified_radius_l2"])
                if res["pred_class"] == int(all_y[i].item()):
                    correct_cert += 1
        cert_summary[m_name] = {
            "n": n_cert,
            "sigma": sigma,
            "certified_acc_pct": round(100.0 * correct_cert / n_cert, 2),
            "abstain_pct": round(100.0 * abstains / n_cert, 2),
            "mean_certified_radius_l2": round(float(np.mean(radii)) if radii else 0.0, 4),
        }
        print(f" - {m_name}: {cert_summary[m_name]}")
    summary["certified_smoothing"] = cert_summary

    # 6. Real Backdoor Attack (BadNets) — Slide 15 & 17
    if "backdoor" in models:
        print("\n=== 6. REAL BACKDOOR ATTACK (BADNETS POISONING) ===")
        bd_model = models["backdoor"]
        x_trig = apply_backdoor_trigger(all_x, patch_size=bd_patch, value=1.0)

        std_on_c, _ = predict_batch(std_model, all_x, device)
        std_on_t, _ = predict_batch(std_model, x_trig, device)
        bd_on_c, _ = predict_batch(bd_model, all_x, device)
        bd_on_t, _ = predict_batch(bd_model, x_trig, device)

        non_target = (all_y != bd_target)
        bd_summary = {
            "target_class": classes[bd_target],
            "std_clean_acc_pct": round(100.0 * (std_on_c == all_y).float().mean().item(), 2),
            "std_triggered_acc_pct": round(100.0 * (std_on_t == all_y).float().mean().item(), 2),
            "std_triggered_target_asr_pct": round(100.0 * ((std_on_t == bd_target) & non_target).sum().item() / max(non_target.sum().item(), 1), 2),
            "backdoor_clean_acc_pct": round(100.0 * (bd_on_c == all_y).float().mean().item(), 2),
            "backdoor_triggered_acc_pct": round(100.0 * (bd_on_t == all_y).float().mean().item(), 2),
            "backdoor_triggered_target_asr_pct": round(100.0 * ((bd_on_t == bd_target) & non_target).sum().item() / max(non_target.sum().item(), 1), 2),
        }
        summary["backdoor_badnets"] = bd_summary
        print(" - Backdoor Summary:", bd_summary)

        # Xuất ảnh minh họa Backdoor trên 1 mẫu không thuộc lớp target
        demo_idx = int(torch.where(non_target & (std_on_c == all_y) & (bd_on_c == all_y))[0][0].item()) if (non_target & (std_on_c == all_y) & (bd_on_c == all_y)).any() else 0
        with torch.no_grad():
            def fmt(m, img):
                p = F.softmax(m(img.unsqueeze(0)), dim=1)[0]
                k = int(p.argmax().item())
                return f"{classes[k]} ({p[k].item()*100:.1f}%)"

            preds_dict = {
                "clean_on_clean": fmt(std_model, all_x[demo_idx]),
                "bd_on_clean": fmt(bd_model, all_x[demo_idx]),
                "clean_on_trig": fmt(std_model, x_trig[demo_idx]),
                "bd_on_trig": fmt(bd_model, x_trig[demo_idx]),
            }
        visualize_backdoor_demo(
            all_x[demo_idx],
            x_trig[demo_idx],
            preds_dict,
            classes[int(all_y[demo_idx].item())],
            classes[bd_target],
            save_path=str(out_dir / "backdoor_demo.png"),
        )

    df_rows = pd.DataFrame(rows)
    print("\n=== SUMMARY TABLE (CV SUITE) ===")
    print(df_rows.to_string(index=False))
    df_rows.to_csv(out_dir / "cv_suite_metrics.csv", index=False)
    df_did.to_csv(out_dir / "defense_in_depth_metrics.csv", index=False)
    with open(out_dir / "cv_suite_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSaved outputs to {out_dir}")


if __name__ == "__main__":
    main()

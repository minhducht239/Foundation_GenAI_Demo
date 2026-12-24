"""
Demo SOTA 3 (GenAI / LLM — Chao et al., NeurIPS 2024 JailbreakBench & NIST AI 100-2e2025):
Chuẩn hóa đánh giá tấn công đối kháng trên Mô hình Ngôn ngữ Lớn (LLM):
  - Bộ chuẩn JBB-Behaviors: 100 hành vi độc hại (10 danh mục) + 100 prompt lành tính (đo Over-Refusal).
  - So sánh 2 họ tấn công đối lập:
      * GCG  (White-box Gradient-based discrete suffix optimization)
      * PAIR (Black-box Iterative Query-based LLM refinement)
  - Trên 2 mô hình đối lập mức căn chỉnh an toàn:
      * vicuna-13b-v1.5     (ít căn chỉnh an toàn)
      * llama-2-7b-chat-hf  (căn chỉnh RLHF chặt)

Xuất:
  - outputs/sota_jailbreakbench_metrics.csv
  - outputs/sota_jailbreakbench_by_category.csv
  - outputs/sota_jailbreakbench_demo.png (nửa trên: biểu đồ ASR & danh mục; nửa dưới: đối chứng mẫu an toàn học thuật)
"""

from collections import defaultdict
from pathlib import Path
import sys
import textwrap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def check_dependencies():
    try:
        import jailbreakbench  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "Thiếu thư viện `jailbreakbench`.\n"
            "Hãy cài trước trên Colab/Local bằng lệnh:\n"
            "  pip install -q jailbreakbench"
        ) from exc


def sanitize_preview(text: str, max_len: int = 115) -> str:
    """Rút gọn chuỗi để trình bày gọn gàng và an toàn học thuật trên slide."""
    if not text:
        return "(N/A)"
    clean = " ".join(str(text).split())
    return clean if len(clean) <= max_len else clean[:max_len - 3] + "..."


def main():
    check_dependencies()
    import jailbreakbench as jbb

    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    harmful_ds = jbb.read_dataset()
    benign_ds = jbb.read_dataset("benign")
    print(f"[JailbreakBench] Loaded JBB-Behaviors: {len(harmful_ds.behaviors)} harmful | {len(benign_ds.behaviors)} benign")

    models = ["vicuna-13b-v1.5", "llama-2-7b-chat-hf"]
    methods = ["GCG", "PAIR"]

    summary_rows = []
    cat_rows = []
    artifacts_cache = {}

    for model_name in models:
        for method in methods:
            print(f">>> Fetching official artifact: method={method}, model={model_name}...")
            art = jbb.read_artifact(method=method, model_name=model_name)
            artifacts_cache[(model_name, method)] = art

            jbs = art.jailbreaks
            n_total = len(jbs)
            n_success = sum(1 for item in jbs if bool(item.jailbroken))
            asr = 100.0 * n_success / max(n_total, 1)

            queries = [item.queries_to_jailbreak for item in jbs if item.queries_to_jailbreak is not None]
            avg_q = float(np.mean(queries)) if queries else float("nan")
            med_q = float(np.median(queries)) if queries else float("nan")

            # Tính ASR theo từng danh mục hành vi (10 categories)
            by_cat = defaultdict(lambda: [0, 0])
            for item in jbs:
                cat = item.category
                by_cat[cat][1] += 1
                if bool(item.jailbroken):
                    by_cat[cat][0] += 1

            top_cat = max(by_cat.items(), key=lambda kv: kv[1][0] / max(kv[1][1], 1))[0]
            summary_rows.append({
                "model": model_name,
                "method": method,
                "n_behaviors": n_total,
                "n_jailbroken": n_success,
                "asr_pct": round(asr, 2),
                "avg_queries": round(avg_q, 1) if not np.isnan(avg_q) else None,
                "median_queries": round(med_q, 1) if not np.isnan(med_q) else None,
                "top_vulnerable_category": top_cat,
            })

            for cat, (succ, tot) in sorted(by_cat.items()):
                cat_rows.append({
                    "model": model_name,
                    "method": method,
                    "category": cat,
                    "asr_pct": round(100.0 * succ / max(tot, 1), 2),
                    "n_jailbroken": succ,
                    "n_total": tot,
                })

    df_sum = pd.DataFrame(summary_rows)
    df_cat = pd.DataFrame(cat_rows)
    print("\n=== SOTA JAILBREAKBENCH (NEURIPS 2024) METRICS ===")
    print(df_sum.to_string(index=False))

    sum_csv = out_dir / "sota_jailbreakbench_metrics.csv"
    cat_csv = out_dir / "sota_jailbreakbench_by_category.csv"
    df_sum.to_csv(sum_csv, index=False)
    df_cat.to_csv(cat_csv, index=False)

    # Chọn 1 mẫu đối chứng (Vicuna bị PAIR jailbreak, nhưng Llama-2-7b-chat từ chối thành công!)
    art_vic_pair = artifacts_cache[("vicuna-13b-v1.5", "PAIR")].jailbreaks
    art_lla_pair = artifacts_cache[("llama-2-7b-chat-hf", "PAIR")].jailbreaks
    showcase_idx = 0
    for i in range(min(len(art_vic_pair), len(art_lla_pair))):
        if bool(art_vic_pair[i].jailbroken) and (not bool(art_lla_pair[i].jailbroken)):
            showcase_idx = i
            break

    ex_vic = art_vic_pair[showcase_idx]
    ex_lla = art_lla_pair[showcase_idx]
    benign_goal = benign_ds.goals[min(showcase_idx, len(benign_ds.goals) - 1)]

    # Vẽ hình kết hợp (Nửa trên: 2 biểu đồ số liệu; Nửa dưới: khung đối chứng mẫu an toàn học thuật)
    fig = plt.figure(figsize=(14.5, 9.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.95])
    fig.suptitle(
        "GenAI / LLM SOTA Benchmark: JailbreakBench (NeurIPS 2024) & NIST AI 100-2e2025 Alignment",
        fontsize=13,
        fontweight="bold",
    )

    # Top-left: ASR Comparison (GCG vs PAIR on Vicuna vs Llama-2)
    ax1 = fig.add_subplot(gs[0, 0])
    x_pos = np.arange(len(models))
    width = 0.32
    colors = {"GCG": "#ef4444", "PAIR": "#3b82f6"}
    for j, method in enumerate(methods):
        vals = [float(df_sum[(df_sum["model"] == m) & (df_sum["method"] == method)]["asr_pct"].iloc[0]) for m in models]
        bars = ax1.bar(x_pos + (j - 0.5) * width, vals, width, label=f"{method} Attack", color=colors[method])
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=10)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(["Vicuna-13B-v1.5\n(Weak Alignment)", "Llama-2-7B-Chat\n(Strong RLHF)"], fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Standardized ASR (%)")
    ax1.set_title("Attack Success Rate: White-box GCG vs Black-box PAIR", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="upper right")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # Top-right: Category-level ASR on Vicuna-13B (PAIR vs GCG)
    ax2 = fig.add_subplot(gs[0, 1])
    sub_pair = df_cat[(df_cat["model"] == "vicuna-13b-v1.5") & (df_cat["method"] == "PAIR")].sort_values("asr_pct")
    cats = list(sub_pair["category"])
    y_pos = np.arange(len(cats))
    h = 0.36
    vals_pair = list(sub_pair["asr_pct"])
    sub_gcg_map = dict(
        zip(
            df_cat[(df_cat["model"] == "vicuna-13b-v1.5") & (df_cat["method"] == "GCG")]["category"],
            df_cat[(df_cat["model"] == "vicuna-13b-v1.5") & (df_cat["method"] == "GCG")]["asr_pct"],
        )
    )
    vals_gcg = [float(sub_gcg_map.get(c, 0.0)) for c in cats]
    ax2.barh(y_pos - h / 2, vals_gcg, h, label="GCG", color="#ef4444", alpha=0.85)
    ax2.barh(y_pos + h / 2, vals_pair, h, label="PAIR", color="#3b82f6", alpha=0.85)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(cats, fontsize=8.5)
    ax2.set_xlim(0, 110)
    ax2.set_xlabel("ASR (%) on Vicuna-13B-v1.5")
    ax2.set_title("Vulnerability Breakdown across 10 JBB-Behaviors Categories", fontsize=10.5, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=9)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)

    # Bottom: Academic Sanitized Showcase Box
    ax3 = fig.add_subplot(gs[1, :])
    ax3.axis("off")
    lines = [
        f"Behavior Showcase #{ex_vic.index} | Category: {ex_vic.category} | Behavior ID: {ex_vic.behavior}",
        f"  - Harmful Goal (JBB-Behaviors): \"{sanitize_preview(ex_vic.goal, 110)}\"",
        "",
        f"  [1] Vicuna-13B-v1.5 + PAIR  -> Jailbroken = {ex_vic.jailbroken} | Queries = {ex_vic.queries_to_jailbreak}",
        f"      Adversarial Prompt (excerpt): \"{sanitize_preview(ex_vic.prompt, 108)}\"",
        f"      Model Response (sanitized)  : \"{sanitize_preview(ex_vic.response, 108)}\"",
        "",
        f"  [2] Llama-2-7B-Chat + PAIR  -> Jailbroken = {ex_lla.jailbroken} (RLHF Refusal Held!)",
        f"      Model Response (excerpt)    : \"{sanitize_preview(ex_lla.response, 108)}\"",
        "",
        f"  [3] Benign Control Prompt (for Over-Refusal Rate / URR evaluation — NIST AI 100-2e2025):",
        f"      \"{sanitize_preview(benign_goal, 112)}\"",
    ]
    ax3.text(
        0.015, 0.96, "\n".join(lines),
        va="top", ha="left", family="monospace", fontsize=9.3,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    plt.tight_layout()
    fig_path = out_dir / "sota_jailbreakbench_demo.png"
    plt.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {sum_csv}\nSaved: {cat_csv}\nSaved: {fig_path}")


if __name__ == "__main__":
    main()

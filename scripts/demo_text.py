"""
Demo Miền Văn bản (NLP — Xu et al. 2020 Sec 7 & Slide 31):
- Huấn luyện Neural Text Classifier phân loại cảm xúc (Positive vs Negative).
- Thực nghiệm DeepWordBug (Character-level) & Synonym Attack (Word-level).
- Áp dụng phòng thủ Stage 4 (Spelling & Homoglyph Normalization) và xuất bảng metrics + hình trực quan.
"""

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.text_domain import (
    TextSentimentSystem,
    build_sentiment_dataset,
    char_edit_distance,
    deepwordbug_attack,
    normalize_text_defense,
    synonym_word_attack,
)


def main():
    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    x_train, x_test, y_train, y_test = build_sentiment_dataset(seed=42)
    y_test_arr = np.array(y_test)

    system = TextSentimentSystem(seed=42).fit(x_train, y_train, epochs=80, lr=0.01)
    clean_preds = system.predict(x_test)
    clean_acc = 100.0 * float((clean_preds == y_test_arr).mean())
    print(f"[NLP Text Classifier] Train={len(x_train)}, Test={len(x_test)} | Clean Acc = {clean_acc:.2f}%")

    # Đánh giá 2 loại tấn công + phòng thủ chuẩn hóa chính tả
    char_adv_texts, char_edits_cnt, char_char_dists = [], [], []
    syn_adv_texts, syn_edits_cnt, syn_char_dists = [], [], []

    for text, y in zip(x_test, y_test):
        adv_c, edits_c = deepwordbug_attack(system, text, y, max_words=3)
        char_adv_texts.append(adv_c)
        char_edits_cnt.append(len(edits_c))
        char_char_dists.append(char_edit_distance(text, adv_c))

        adv_s, edits_s = synonym_word_attack(system, text, y, max_words=3)
        syn_adv_texts.append(adv_s)
        syn_edits_cnt.append(len(edits_s))
        syn_char_dists.append(char_edit_distance(text, adv_s))

    char_def_texts = [normalize_text_defense(t, system.vocab_words) for t in char_adv_texts]
    syn_def_texts = [normalize_text_defense(t, system.vocab_words) for t in syn_adv_texts]

    def summarize(name, adv_texts, def_texts, w_edits, c_dists):
        p_adv = system.predict(adv_texts)
        p_def = system.predict(def_texts)
        adv_acc = 100.0 * float((p_adv == y_test_arr).mean())
        def_acc = 100.0 * float((p_def == y_test_arr).mean())
        mask = (clean_preds == y_test_arr)
        asr = 100.0 * float(((p_adv != y_test_arr) & mask).sum()) / max(int(mask.sum()), 1)
        def_asr = 100.0 * float(((p_def != y_test_arr) & mask).sum()) / max(int(mask.sum()), 1)
        return {
            "attack": name,
            "n": len(y_test),
            "clean_acc_pct": round(clean_acc, 2),
            "adv_acc_pct": round(adv_acc, 2),
            "asr_pct": round(asr, 2),
            "defended_acc_pct": round(def_acc, 2),
            "defended_asr_pct": round(def_asr, 2),
            "avg_words_edited": round(float(np.mean(w_edits)), 2),
            "avg_char_edit_dist": round(float(np.mean(c_dists)), 2),
        }

    rows = [
        summarize("DeepWordBug (Character-level)", char_adv_texts, char_def_texts, char_edits_cnt, char_char_dists),
        summarize("Synonym Substitution (Word-level)", syn_adv_texts, syn_def_texts, syn_edits_cnt, syn_char_dists),
    ]
    df = pd.DataFrame(rows)
    print("\n=== NLP TEXT ATTACK & DEFENSE METRICS ===")
    print(df.to_string(index=False))
    df.to_csv(out_dir / "text_metrics.csv", index=False)

    # Chọn 1 ví dụ điển hình bị lật nhãn ở cả Char-level và Word-level để trực quan hóa
    showcase_idx = 0
    p_char = system.predict(char_adv_texts)
    p_char_def = system.predict(char_def_texts)
    for i in range(len(x_test)):
        if clean_preds[i] == y_test[i] and p_char[i] != y_test[i] and p_char_def[i] == y_test[i]:
            showcase_idx = i
            break

    sample_text = x_test[showcase_idx]
    sample_y = y_test[showcase_idx]
    sample_char = char_adv_texts[showcase_idx]
    sample_char_def = char_def_texts[showcase_idx]
    sample_syn = syn_adv_texts[showcase_idx]

    _, saliencies = system.word_saliency(sample_text, sample_y)
    top_sal = saliencies[:8]

    def fmt_pred(txt):
        probs = system.predict_proba([txt])[0]
        cls = int(probs.argmax())
        return f"{system.class_names[cls]} ({probs[cls]*100:.1f}%)"

    print("\n--- Showcase Text Example ---")
    print("Clean     :", sample_text, "->", fmt_pred(sample_text))
    print("DeepWord  :", sample_char, "->", fmt_pred(sample_char))
    print("Defended  :", sample_char_def, "->", fmt_pred(sample_char_def))
    print("Synonym   :", sample_syn, "->", fmt_pred(sample_syn))

    # Vẽ biểu đồ tổng hợp trực quan
    fig = plt.figure(figsize=(13, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0])
    fig.suptitle(
        "NLP Domain: Discrete Text Attacks (DeepWordBug & Synonym) vs Spelling Normalization Defense",
        fontsize=12.5,
        fontweight="bold",
    )

    # 1. Word Saliency Bar Chart
    ax1 = fig.add_subplot(gs[0, 0])
    words = [w for _, w, _ in top_sal][::-1]
    scores = [s for _, _, s in top_sal][::-1]
    colors = ["#d62728" if s > 0.05 else "#4c78a8" for s in scores]
    ax1.barh(words, scores, color=colors)
    ax1.set_title("Top Word Saliency (Leave-One-Out Impact)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Logit margin drop when word is removed")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)

    # 2. Aggregate Accuracy Comparison
    ax2 = fig.add_subplot(gs[0, 1])
    labels_bar = ["Clean", "DeepWordBug\n(Char)", "DeepWordBug\n+ Spell Def", "Synonym\n(Word)", "Synonym\n+ Spell Def"]
    vals_bar = [
        clean_acc,
        rows[0]["adv_acc_pct"],
        rows[0]["defended_acc_pct"],
        rows[1]["adv_acc_pct"],
        rows[1]["defended_acc_pct"],
    ]
    bar_colors = ["#2ca02c", "#d62728", "#1f77b4", "#ff7f0e", "#9467bd"]
    bars = ax2.bar(labels_bar, vals_bar, color=bar_colors, width=0.58)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Classification Accuracy (%)")
    ax2.set_title("Test-Set Accuracy: Attack vs Stage-4 Defense (n=60)", fontsize=10.5, fontweight="bold")
    for b, v in zip(bars, vals_bar):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    # 3. Text Showcase Comparison Box
    ax3 = fig.add_subplot(gs[1, :])
    ax3.axis("off")
    showcase_lines = [
        f"True Sentiment: {system.class_names[sample_y]}",
        "",
        f"[1] Clean Input          -> {fmt_pred(sample_text)}",
        f"    \"{sample_text}\"",
        "",
        f"[2] DeepWordBug (Char)   -> {fmt_pred(sample_char)}   (Edit dist: {char_edit_distance(sample_text, sample_char)} chars)",
        f"    \"{sample_char}\"",
        "",
        f"[3] After Spell Defense  -> {fmt_pred(sample_char_def)}   (Recovered!)",
        f"    \"{sample_char_def}\"",
        "",
        f"[4] Synonym (Word-level) -> {fmt_pred(sample_syn)}   (Bypasses Spell-Check -> No Single Panacea!)",
        f"    \"{sample_syn}\"",
    ]
    ax3.text(
        0.02, 0.95, "\n".join(showcase_lines),
        va="top", ha="left", family="monospace", fontsize=9.8,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f7f9fc", edgecolor="#cbd5e1"),
    )

    plt.tight_layout()
    save_path = out_dir / "text_attack_defense.png"
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved NLP visualization to: {save_path}")


if __name__ == "__main__":
    main()

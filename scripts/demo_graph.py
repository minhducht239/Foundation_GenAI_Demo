"""
Demo Miền Đồ thị (GNN/GCN — Xu et al. 2020 Sec 6, Zhou et al. Sec 4.5.2 & Slide 4, 30):
- Huấn luyện 2-layer GCN phát hiện gian lận tài chính (Trusted vs Fraud).
- Thực hiện Zügner's Greedy Edge Attack (thêm/xóa cạnh nối nút mục tiêu, không sửa đặc trưng nút).
- Áp dụng phòng thủ Stage 4 GCN-Jaccard (cắt cạnh độ tương đồng thấp) và xuất đồ thị 3 khung so sánh.
"""

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.graph_domain import (
    build_financial_fraud_graph,
    build_nx_graph,
    gcn_jaccard_defense,
    train_gcn,
    zugner_greedy_edge_attack,
)


def main():
    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    adj, feats, labels, train_mask, test_mask = build_financial_fraud_graph(seed=42)
    model = train_gcn(adj, feats, labels, train_mask, epochs=200, lr=0.02, seed=42)
    class_names = ("Trusted", "Fraud")

    x_t = torch.from_numpy(feats)
    with torch.no_grad():
        clean_probs = F.softmax(model(x_t, torch.from_numpy(adj)), dim=1).numpy()
        clean_preds = clean_probs.argmax(axis=1)

    test_nodes = np.where(test_mask)[0]
    clean_test_acc = 100.0 * float((clean_preds[test_nodes] == labels[test_nodes]).mean())
    print(f"[GCN Financial Fraud] Nodes={len(labels)}, Edges={int(adj.sum()//2)} | Clean Test Acc = {clean_test_acc:.2f}%")

    # Đánh giá trên toàn bộ các nút test được dự đoán đúng ở trạng thái sạch với budget B = 2, 4, 6
    rows = []
    showcase = None
    jaccard_thr = 0.25

    for budget in (2, 4, 6):
        correct_test_nodes = [int(v) for v in test_nodes if clean_preds[v] == labels[v]]
        fooled_cnt = 0
        recovered_cnt = 0
        edges_used = []

        for v in correct_test_nodes:
            y_v = int(labels[v])
            atk_adj, mod_edges = zugner_greedy_edge_attack(model, adj, feats, v, y_v, budget=budget)
            def_adj, pruned = gcn_jaccard_defense(atk_adj, feats, threshold=jaccard_thr)

            with torch.no_grad():
                p_atk = F.softmax(model(x_t, torch.from_numpy(atk_adj)), dim=1).numpy()
                p_def = F.softmax(model(x_t, torch.from_numpy(def_adj)), dim=1).numpy()

            pred_atk = int(p_atk[v].argmax())
            pred_def = int(p_def[v].argmax())
            edges_used.append(len(mod_edges))

            if pred_atk != y_v:
                fooled_cnt += 1
                if pred_def == y_v:
                    recovered_cnt += 1
                    # Chọn 1 nút Fraud điển hình bị đánh lừa thành Trusted rồi được Jaccard cứu lại
                    if budget == 4 and y_v == 1 and showcase is None:
                        showcase = {
                            "node": v,
                            "true_label": y_v,
                            "atk_adj": atk_adj,
                            "def_adj": def_adj,
                            "mod_edges": mod_edges,
                            "pruned": pruned,
                            "p_clean": clean_probs[v],
                            "p_atk": p_atk[v],
                            "p_def": p_def[v],
                            "preds_clean": clean_preds,
                            "preds_atk": p_atk.argmax(axis=1),
                            "preds_def": p_def.argmax(axis=1),
                        }

        n_eval = len(correct_test_nodes)
        asr = 100.0 * fooled_cnt / max(n_eval, 1)
        adv_acc = 100.0 * (n_eval - fooled_cnt) / max(len(test_nodes), 1)
        # Accuracy sau phòng thủ trên tập nút test bị tấn công
        def_recovery_rate = 100.0 * recovered_cnt / max(fooled_cnt, 1)
        def_acc = 100.0 * (n_eval - fooled_cnt + recovered_cnt) / max(len(test_nodes), 1)
        rows.append({
            "budget_edges": budget,
            "n_target_nodes": n_eval,
            "clean_test_acc_pct": round(clean_test_acc, 2),
            "attacked_acc_pct": round(adv_acc, 2),
            "asr_pct": round(asr, 2),
            "jaccard_defended_acc_pct": round(def_acc, 2),
            "jaccard_recovery_rate_pct": round(def_recovery_rate, 2),
            "avg_edges_modified": round(float(np.mean(edges_used)), 2),
        })

    df = pd.DataFrame(rows)
    print("\n=== GRAPH GCN ATTACK (ZUGNER) & DEFENSE (JACCARD) METRICS ===")
    print(df.to_string(index=False))
    df.to_csv(out_dir / "graph_metrics.csv", index=False)

    # Nếu chưa gặp Fraud node ở budget=4 thì chọn nút bị đánh lừa đầu tiên ở budget=6
    if showcase is None:
        v = int([v for v in test_nodes if labels[v] == 1 and clean_preds[v] == 1][0])
        atk_adj, mod_edges = zugner_greedy_edge_attack(model, adj, feats, v, 1, budget=6)
        def_adj, pruned = gcn_jaccard_defense(atk_adj, feats, threshold=jaccard_thr)
        with torch.no_grad():
            p_atk = F.softmax(model(x_t, torch.from_numpy(atk_adj)), dim=1).numpy()
            p_def = F.softmax(model(x_t, torch.from_numpy(def_adj)), dim=1).numpy()
        showcase = {
            "node": v,
            "true_label": 1,
            "atk_adj": atk_adj,
            "def_adj": def_adj,
            "mod_edges": mod_edges,
            "pruned": pruned,
            "p_clean": clean_probs[v],
            "p_atk": p_atk[v],
            "p_def": p_def[v],
            "preds_clean": clean_preds,
            "preds_atk": p_atk.argmax(axis=1),
            "preds_def": p_def.argmax(axis=1),
        }

    # Vẽ trực quan 3 trạng thái đồ thị
    v0 = showcase["node"]
    g_clean = build_nx_graph(adj)
    pos = nx.spring_layout(g_clean, seed=42, k=0.45)

    added_edges = [(u, w) for act, u, w in showcase["mod_edges"] if act == "add"]
    pruned_target_edges = [(i, j) for i, j, _ in showcase["pruned"] if i == v0 or j == v0]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
    fig.suptitle(
        f"Graph Domain (GCN Financial Fraud Detection) | Victim Node #{v0} (True: {class_names[showcase['true_label']]})",
        fontsize=12.5,
        fontweight="bold",
    )

    panels = [
        (
            axes[0],
            adj,
            showcase["preds_clean"],
            f"1. Clean Graph\nNode #{v0}: {class_names[int(showcase['p_clean'].argmax())]} "
            f"({showcase['p_clean'].max()*100:.1f}%)",
            [],
            [],
        ),
        (
            axes[1],
            showcase["atk_adj"],
            showcase["preds_atk"],
            f"2. Zügner Edge Attack (+{len(added_edges)} fake edges)\nNode #{v0}: "
            f"{class_names[int(showcase['p_atk'].argmax())]} ({showcase['p_atk'].max()*100:.1f}%)",
            added_edges,
            [],
        ),
        (
            axes[2],
            showcase["def_adj"],
            showcase["preds_def"],
            f"3. GCN-Jaccard Defense (tau={jaccard_thr})\nNode #{v0}: "
            f"{class_names[int(showcase['p_def'].argmax())]} ({showcase['p_def'].max()*100:.1f}%)",
            [],
            pruned_target_edges,
        ),
    ]

    for ax, cur_adj, preds_vec, title, red_edges, green_edges in panels:
        g_cur = build_nx_graph(cur_adj)
        node_colors = ["#3b82f6" if p == 0 else "#ef4444" for p in preds_vec]
        node_sizes = [280 if i == v0 else 85 for i in range(len(labels))]
        edge_colors = ["#cbd5e1"] * g_cur.number_of_edges()

        nx.draw_networkx_edges(g_cur, pos, ax=ax, edge_color=edge_colors, width=0.9, alpha=0.65)
        if red_edges:
            nx.draw_networkx_edges(
                g_cur, pos, edgelist=red_edges, ax=ax, edge_color="#dc2626", width=2.4, style="dashed"
            )
        if green_edges:
            g_tmp = nx.Graph()
            g_tmp.add_nodes_from(g_cur.nodes())
            g_tmp.add_edges_from(green_edges)
            nx.draw_networkx_edges(
                g_tmp, pos, edgelist=green_edges, ax=ax, edge_color="#16a34a", width=2.2, style="dotted"
            )

        nx.draw_networkx_nodes(
            g_cur, pos, ax=ax, node_color=node_colors, node_size=node_sizes, edgecolors="#1e293b", linewidths=0.8
        )
        # Vòng vàng nổi bật quanh nút mục tiêu v0
        nx.draw_networkx_nodes(
            g_cur, pos, nodelist=[v0], ax=ax, node_color=[node_colors[v0]],
            node_size=340, edgecolors="#facc15", linewidths=3.0,
        )
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")

    # Chú thích chung
    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", label="Predicted Trusted", markerfacecolor="#3b82f6", markersize=9),
        plt.Line2D([0], [0], marker="o", color="w", label="Predicted Fraud", markerfacecolor="#ef4444", markersize=9),
        plt.Line2D([0], [0], marker="o", color="w", label=f"Victim Node #{v0}", markerfacecolor="#ef4444", markeredgecolor="#facc15", markeredgewidth=2.5, markersize=10),
        plt.Line2D([0], [0], color="#dc2626", lw=2.2, ls="--", label="Injected Adversarial Edges"),
        plt.Line2D([0], [0], color="#16a34a", lw=2.2, ls=":", label="Pruned Low-Jaccard Edges"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=5, frameon=False, fontsize=9.5)
    plt.tight_layout(rect=[0, 0.06, 1, 0.93])
    save_path = out_dir / "graph_attack_defense.png"
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved Graph visualization to: {save_path}")


if __name__ == "__main__":
    main()

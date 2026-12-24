"""
Miền Đồ thị (Graph Adversarial Attacks & Defenses — Xu et al. 2020 Sec 6 & Zhou et al. Sec 4.5.2):
- Bối cảnh: Phát hiện Gian lận Tài chính bằng mạng 2-layer GCN (Kipf & Welling) — khớp Slide 4 & Slide 30!
- Tấn công cấu trúc rời rạc (Zügner's Greedy / Nettack-style):
  Thêm/xóa cạnh nối nút mục tiêu (không sửa đặc trưng của nút mục tiêu -> minh họa tính Non-independence).
- Phòng thủ đặc thù Stage 4 (GCN-Jaccard, Wu et al. IJCAI 2019):
  Tính độ tương đồng Jaccard giữa đặc trưng nhị phân của 2 đầu cạnh và cắt tỉa các cạnh bất thường (J < tau).
"""

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_financial_fraud_graph(num_trusted: int = 36, num_fraud: int = 28, feat_dim: int = 16, seed: int = 42):
    """Tạo đồ thị giao dịch tài chính có thuộc tính nhị phân (2 lớp: 0=Trusted, 1=Fraud)."""
    rng = np.random.default_rng(seed)
    n = num_trusted + num_fraud
    labels = np.array([0] * num_trusted + [1] * num_fraud, dtype=np.int64)

    # Thuộc tính nhị phân: Trusted tập trung ở nửa đầu [0..7], Fraud ở nửa sau [8..15], có nhiễu thực tế
    feats = np.zeros((n, feat_dim), dtype=np.float32)
    half = feat_dim // 2
    for i in range(n):
        if labels[i] == 0:
            feats[i, :half] = (rng.random(half) < 0.68).astype(np.float32)
            feats[i, half:] = (rng.random(feat_dim - half) < 0.14).astype(np.float32)
        else:
            feats[i, :half] = (rng.random(half) < 0.14).astype(np.float32)
            feats[i, half:] = (rng.random(feat_dim - half) < 0.68).astype(np.float32)
        # Bảo đảm mỗi nút có ít nhất 1 đặc trưng bật để Jaccard xác định rõ
        if feats[i].sum() == 0:
            feats[i, 0 if labels[i] == 0 else half] = 1.0

    # Xây ma trận kề homophily (giao dịch nội nhóm cao, liên nhóm thấp)
    adj = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            p = 0.16 if labels[i] == labels[j] else 0.012
            if rng.random() < p:
                adj[i, j] = adj[j, i] = 1.0

    # Đảm bảo không có nút cô lập
    for i in range(n):
        if adj[i].sum() == 0:
            same = [j for j in range(n) if j != i and labels[j] == labels[i]]
            j = int(rng.choice(same))
            adj[i, j] = adj[j, i] = 1.0

    # Chia tập train/test bán giám sát (40% train, 60% test)
    idx_0 = np.where(labels == 0)[0]
    idx_1 = np.where(labels == 1)[0]
    rng.shuffle(idx_0)
    rng.shuffle(idx_1)
    n0_tr = int(0.4 * len(idx_0))
    n1_tr = int(0.4 * len(idx_1))

    train_mask = np.zeros(n, dtype=bool)
    train_mask[idx_0[:n0_tr]] = True
    train_mask[idx_1[:n1_tr]] = True
    test_mask = ~train_mask

    return adj, feats, labels, train_mask, test_mask


def normalize_adj(adj: torch.Tensor) -> torch.Tensor:
    """Tính A_hat = D_tilde^{-1/2} (A + I) D_tilde^{-1/2} theo Kipf & Welling (2017)."""
    n = adj.size(0)
    a_tilde = adj + torch.eye(n, device=adj.device, dtype=adj.dtype)
    deg = a_tilde.sum(dim=1)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
    return deg_inv_sqrt.unsqueeze(1) * a_tilde * deg_inv_sqrt.unsqueeze(0)


class SimpleGCN(nn.Module):
    """2-layer Graph Convolutional Network (Xu et al. 2020 Sec 6.1)."""

    def __init__(self, in_dim: int, hidden_dim: int = 16, num_classes: int = 2):
        super().__init__()
        self.w1 = nn.Linear(in_dim, hidden_dim)
        self.w2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        a_hat = normalize_adj(adj)
        h = F.relu(a_hat @ self.w1(x))
        h = F.dropout(h, p=0.3, training=self.training)
        return a_hat @ self.w2(h)


def train_gcn(adj_np, feats_np, labels_np, train_mask, epochs: int = 200, lr: float = 0.02, seed: int = 42):
    torch.manual_seed(seed)
    adj = torch.from_numpy(adj_np)
    x = torch.from_numpy(feats_np)
    y = torch.from_numpy(labels_np)
    mask = torch.from_numpy(train_mask)

    model = SimpleGCN(feats_np.shape[1], hidden_dim=16, num_classes=2)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(x, adj)
        loss = F.cross_entropy(logits[mask], y[mask])
        loss.backward()
        opt.step()
    model.eval()
    return model


@torch.no_grad()
def zugner_greedy_edge_attack(
    model: SimpleGCN,
    adj_np: np.ndarray,
    feats_np: np.ndarray,
    target_node: int,
    true_label: int,
    budget: int = 4,
):
    """Zügner's Greedy / Nettack-style Edge Perturbation Attack (Xu et al. Sec 6.2).
    Không sửa đặc trưng của nút mục tiêu; chỉ chọn tham lam tối đa `budget` cạnh để thêm/xóa
    nhằm tối đa hóa margin lớp sai cho nút `target_node`.
    """
    model.eval()
    n = adj_np.shape[0]
    cur_adj = adj_np.copy()
    x = torch.from_numpy(feats_np)
    modified_edges = []

    for _ in range(budget):
        logits = model(x, torch.from_numpy(cur_adj))
        if int(logits[target_node].argmax().item()) != true_label:
            break

        best_score = -1e9
        best_u = None
        best_action = None

        for u in range(n):
            if u == target_node:
                continue
            cand_adj = cur_adj.copy()
            if cand_adj[target_node, u] == 0:
                cand_adj[target_node, u] = cand_adj[u, target_node] = 1.0
                action = "add"
            else:
                # Không xóa nếu làm nút cô lập
                if cand_adj[target_node].sum() <= 1:
                    continue
                cand_adj[target_node, u] = cand_adj[u, target_node] = 0.0
                action = "remove"

            cand_logits = model(x, torch.from_numpy(cand_adj))[target_node]
            other = 1 - true_label
            margin = float((cand_logits[other] - cand_logits[true_label]).item())
            if margin > best_score:
                best_score = margin
                best_u = u
                best_action = action

        if best_u is None:
            break
        if best_action == "add":
            cur_adj[target_node, best_u] = cur_adj[best_u, target_node] = 1.0
        else:
            cur_adj[target_node, best_u] = cur_adj[best_u, target_node] = 0.0
        modified_edges.append((best_action, target_node, best_u))

    return cur_adj, modified_edges


def gcn_jaccard_defense(adj_np: np.ndarray, feats_np: np.ndarray, threshold: float = 0.25):
    """Stage 4 Graph Defense — GCN-Jaccard (Wu et al. IJCAI 2019 / Zhou et al. Sec 4.5.2).
    Tính độ tương đồng Jaccard đặc trưng nhị phân trên mọi cạnh và cắt bỏ các cạnh bất thường (J < threshold).
    """
    n = adj_np.shape[0]
    defended_adj = adj_np.copy()
    pruned_edges = []
    b_feats = (feats_np > 0.5)

    for i in range(n):
        for j in range(i + 1, n):
            if adj_np[i, j] > 0:
                inter = float(np.logical_and(b_feats[i], b_feats[j]).sum())
                union = float(np.logical_or(b_feats[i], b_feats[j]).sum())
                jaccard = inter / union if union > 0 else 0.0
                if jaccard < threshold:
                    defended_adj[i, j] = defended_adj[j, i] = 0.0
                    pruned_edges.append((i, j, round(jaccard, 3)))

    return defended_adj, pruned_edges


def build_nx_graph(adj_np: np.ndarray) -> nx.Graph:
    g = nx.Graph()
    n = adj_np.shape[0]
    g.add_nodes_from(range(n))
    rows, cols = np.where(np.triu(adj_np, k=1) > 0)
    for u, v in zip(rows.tolist(), cols.tolist()):
        g.add_edge(u, v)
    return g

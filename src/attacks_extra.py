import torch
import torch.nn as nn
import torch.nn.functional as F


def cw_l2_attack(model, images, labels, c=1.0, kappa=0.0, steps=100, lr=0.01):
    """Carlini & Wagner L2 untargeted attack (tối ưu margin trên logits)."""
    device = next(model.parameters()).device
    x = images.clone().detach().to(device)
    y = labels.to(device)
    num_classes = model(x[:1]).shape[1]

    # Biến đổi arctanh để giữ x_adv trong [0, 1]
    x_tanh = torch.atanh(torch.clamp(x * 2 - 1, -0.999999, 0.999999))
    w = torch.zeros_like(x_tanh, requires_grad=True)
    optimizer = torch.optim.Adam([w], lr=lr)

    y_onehot = F.one_hot(y, num_classes=num_classes).float()
    best_adv = x.clone()
    best_dist = torch.full((x.size(0),), float("inf"), device=device)

    for _ in range(steps):
        adv = 0.5 * (torch.tanh(x_tanh + w) + 1.0)
        logits = model(adv)

        real = (logits * y_onehot).sum(dim=1)
        other = (logits - y_onehot * 1e4).max(dim=1).values
        # Untargeted: muốn real - other < -kappa
        loss_margin = torch.clamp(real - other + kappa, min=0.0)
        l2_dist = (adv - x).flatten(1).norm(p=2, dim=1)

        loss = (l2_dist.pow(2) + c * loss_margin).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        pred = logits.argmax(dim=1)
        fooled = (pred != y) & (l2_dist < best_dist)
        best_dist = torch.where(fooled, l2_dist, best_dist)
        best_adv = torch.where(fooled.view(-1, 1, 1, 1), adv.detach(), best_adv)

    return best_adv.detach()


def transfer_attack(surrogate_model, images, labels, attack_fn, **atk_kwargs):
    """Transfer-based black-box: tạo mẫu trên surrogate_model rồi đánh giá trên target_model."""
    surrogate_model.eval()
    return attack_fn(surrogate_model, images, labels, **atk_kwargs)


def compute_uap(model, loader, eps=8 / 255, delta_step=2 / 255, max_iters=5, fool_target=0.7):
    """Universal Adversarial Perturbation (tính 1 vector nhiễu chung cho tập ảnh)."""
    device = next(model.parameters()).device
    model.eval()
    v = torch.zeros(1, 3, 1, 1, device=device)

    # Khởi tạo theo kích thước batch đầu tiên
    first_x, _ = next(iter(loader))
    v = torch.zeros((1, *first_x.shape[1:]), device=device)

    all_x, all_y = [], []
    for x, y in loader:
        all_x.append(x)
        all_y.append(y)
    all_x = torch.cat(all_x, dim=0).to(device)
    all_y = torch.cat(all_y, dim=0).to(device)

    for _ in range(max_iters):
        for i in range(0, all_x.size(0), 64):
            xb = all_x[i:i + 64]
            yb = all_y[i:i + 64]
            adv_b = torch.clamp(xb + v, 0.0, 1.0).detach().requires_grad_(True)
            logits = model(adv_b)
            loss = F.cross_entropy(logits, yb)
            model.zero_grad()
            loss.backward()

            v = (v + delta_step * adv_b.grad.mean(dim=0, keepdim=True).sign()).detach()
            v = torch.clamp(v, -eps, eps)

        with torch.no_grad():
            preds = model(torch.clamp(all_x + v, 0.0, 1.0)).argmax(dim=1)
            fool_rate = (preds != all_y).float().mean().item()
        if fool_rate >= fool_target:
            break
    return v.detach()


def apply_backdoor_trigger(images, patch_size=4, value=1.0):
    """Gắn trigger vuông nhỏ ở góc dưới-phải để minh họa Backdoor / Poisoning."""
    out = images.clone()
    out[..., -patch_size:, -patch_size:] = value
    return out

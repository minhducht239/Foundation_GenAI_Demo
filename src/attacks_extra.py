import math
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF


def cw_l2_attack(model, images, labels, c=1.0, kappa=0.0, steps=100, lr=0.01, targeted: bool = False):
    """Carlini & Wagner L2 attack (tối ưu margin trực tiếp trên logits Z(x')).
    Hỗ trợ cả Untargeted (labels=y) và Targeted (labels=target t).
    """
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

        target_or_real = (logits * y_onehot).sum(dim=1)
        other = (logits - y_onehot * 1e4).max(dim=1).values
        if targeted:
            # Targeted: muốn other - target_logit < -kappa
            loss_margin = torch.clamp(other - target_or_real + kappa, min=0.0)
        else:
            # Untargeted: muốn real - other < -kappa
            loss_margin = torch.clamp(target_or_real - other + kappa, min=0.0)

        l2_dist = (adv - x).flatten(1).norm(p=2, dim=1)
        loss = (l2_dist.pow(2) + c * loss_margin).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        pred = logits.argmax(dim=1)
        success = (pred == y) if targeted else (pred != y)
        fooled = success & (l2_dist < best_dist)
        best_dist = torch.where(fooled, l2_dist, best_dist)
        best_adv = torch.where(fooled.view(-1, 1, 1, 1), adv.detach(), best_adv)

    return best_adv.detach()


def fgsm_softmax_attack(model, images, labels, eps=8 / 255):
    """FGSM tính đạo hàm trực tiếp trên xác suất Softmax F_1(x) (không qua log-softmax).
    Dùng để minh họa hiện tượng Gradient Masking / Vanishing Gradient của Defensive Distillation (T=100):
    khi logits bị phóng đại ~100 lần, Softmax ở T=1 bão hòa về 0/1 (float32) làm grad ~ 0.
    """
    device = next(model.parameters()).device
    images = images.clone().detach().to(device)
    labels = labels.to(device)
    images.requires_grad = True

    logits = model(images)
    probs = F.softmax(logits, dim=1)
    true_probs = probs.gather(1, labels.unsqueeze(1)).squeeze(1)
    # Tối đa hóa (1 - P(y|x)) => tăng lỗi dự đoán bằng đạo hàm trực tiếp của Softmax
    loss = (1.0 - true_probs).mean()
    model.zero_grad()
    loss.backward()

    grad_sign = images.grad.sign()
    adv_images = torch.clamp(images + eps * grad_sign, 0.0, 1.0)
    return adv_images.detach()


def transfer_attack(surrogate_model, images, labels, attack_fn, **atk_kwargs):
    """Transfer-based black-box: tạo mẫu trên surrogate_model rồi đánh giá trên target_model."""
    surrogate_model.eval()
    return attack_fn(surrogate_model, images, labels, **atk_kwargs)


def compute_uap(model, loader, eps=8 / 255, delta_step=2 / 255, max_iters=5, fool_target=0.7):
    """Universal Adversarial Perturbation (tính 1 vector nhiễu chung cho tập ảnh)."""
    device = next(model.parameters()).device
    model.eval()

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


@torch.no_grad()
def square_attack(model, images, labels, eps=8 / 255, n_queries=200, p_init=0.8, seed=42):
    """Score-based Black-box L_inf Square Attack (Andriushchenko et al., ECCV 2020).
    Không dùng gradient; chỉ truy vấn xác suất/logit đầu ra và tìm kiếm ngẫu nhiên theo ô vuông.
    Trả về (adv_images, queries_used_per_sample).
    """
    device = next(model.parameters()).device
    model.eval()
    rng = np.random.default_rng(seed)

    x = images.clone().detach().to(device)
    y = labels.to(device)
    b, c, h, w = x.shape

    def margin_loss(imgs):
        logits = model(imgs)
        probs = F.softmax(logits, dim=1)
        idx = torch.arange(imgs.size(0), device=device)
        y_prob = probs[idx, y]
        tmp = probs.clone()
        tmp[idx, y] = -1.0
        other_prob = tmp.max(dim=1).values
        return y_prob - other_prob, probs.argmax(dim=1)

    # Khởi tạo sọc dọc +/- eps đặc trưng của Square Attack
    init_stripes = torch.from_numpy(rng.choice([-eps, eps], size=(b, c, 1, w)).astype(np.float32)).to(device)
    x_best = torch.clamp(x + init_stripes.expand(b, c, h, w), 0.0, 1.0)
    loss_best, preds = margin_loss(x_best)
    queries = torch.ones(b, dtype=torch.long, device=device)

    for q in range(1, n_queries):
        active = (preds == y)
        if not active.any():
            break

        # Thu nhỏ dần kích thước ô vuông theo lịch trình
        frac = q / max(n_queries, 1)
        if frac < 0.1:
            p = p_init
        elif frac < 0.25:
            p = p_init / 2
        elif frac < 0.5:
            p = p_init / 4
        elif frac < 0.75:
            p = p_init / 8
        else:
            p = p_init / 16
        s = max(1, int(round(math.sqrt(p * h * w))))
        s = min(s, h, w)

        x_cand = x_best.clone()
        active_idx = torch.where(active)[0].tolist()
        for idx_i in active_idx:
            r0 = int(rng.integers(0, h - s + 1))
            c0 = int(rng.integers(0, w - s + 1))
            delta_patch = torch.from_numpy(
                rng.choice([-eps, eps], size=(c, 1, 1)).astype(np.float32)
            ).to(device)
            x_cand[idx_i, :, r0:r0 + s, c0:c0 + s] = torch.clamp(
                x[idx_i, :, r0:r0 + s, c0:c0 + s] + delta_patch, 0.0, 1.0
            )

        cand_loss, cand_preds = margin_loss(x_cand)
        improved = active & (cand_loss < loss_best)
        x_best = torch.where(improved.view(-1, 1, 1, 1), x_cand, x_best)
        loss_best = torch.where(improved, cand_loss, loss_best)
        preds = torch.where(improved, cand_preds, preds)
        queries = queries + active.long()

    return x_best.detach(), queries.cpu()


@torch.no_grad()
def geometric_attack(model, images, labels, max_angle=12.0, max_shift=0.08, max_brightness=0.15, trials=25, seed=42):
    """Tấn công biến đổi hình học & ánh sáng (Long et al. 2022 Sec 4.4 / Slide 28).
    Xoay, dịch chuyển nhẹ và chỉnh độ sáng không sửa pixel độc lập theo chuẩn L_inf.
    """
    device = next(model.parameters()).device
    model.eval()
    rng = np.random.default_rng(seed)

    x = images.clone().detach().to(device)
    y = labels.to(device)
    b, _, h, w = x.shape

    best_adv = x.clone()
    best_conf = F.softmax(model(x), dim=1)[torch.arange(b, device=device), y]
    fooled = model(x).argmax(dim=1) != y

    for _ in range(trials):
        if fooled.all():
            break
        angle = float(rng.uniform(-max_angle, max_angle))
        tx = int(round(rng.uniform(-max_shift, max_shift) * w))
        ty = int(round(rng.uniform(-max_shift, max_shift) * h))
        bright = float(rng.uniform(1.0 - max_brightness, 1.0 + max_brightness))

        cand = TF.affine(x, angle=angle, translate=[tx, ty], scale=1.0, shear=[0.0, 0.0])
        cand = torch.clamp(cand * bright, 0.0, 1.0)
        probs = F.softmax(model(cand), dim=1)
        conf = probs[torch.arange(b, device=device), y]
        pred = probs.argmax(dim=1)

        better = (~fooled) & ((pred != y) | (conf < best_conf))
        best_adv = torch.where(better.view(-1, 1, 1, 1), cand, best_adv)
        best_conf = torch.where(better, conf, best_conf)
        fooled = fooled | (pred != y)

    return best_adv.detach()


def apply_backdoor_trigger(images, patch_size=4, value=1.0, pattern: str = "checker"):
    """Gắn trigger nhỏ ở góc dưới-phải để minh họa BadNets Backdoor / Data Poisoning."""
    out = images.clone()
    if pattern == "solid":
        out[..., -patch_size:, -patch_size:] = value
    else:
        # Mẫu bàn cờ nổi bật giúp mạng học trigger nhanh và rõ khi trực quan hóa
        grid = torch.zeros((patch_size, patch_size), device=images.device, dtype=images.dtype)
        for r in range(patch_size):
            for c in range(patch_size):
                grid[r, c] = value if (r + c) % 2 == 0 else 0.0
        out[..., -patch_size:, -patch_size:] = grid
    return out


def _gaussian_window(window_size: int = 7, sigma: float = 1.5, channels: int = 3, device="cpu"):
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_2d = (g.unsqueeze(1) @ g.unsqueeze(0)).unsqueeze(0).unsqueeze(0)
    return window_2d.expand(channels, 1, window_size, window_size).contiguous()


@torch.no_grad()
def compute_imperceptibility_metrics(x_clean: torch.Tensor, x_adv: torch.Tensor):
    """Đo lường đa chuẩn cho Stage 5 (Revisit Imperceptibility): L0, L2, Linf, PSNR (dB), SSIM."""
    xc = x_clean.detach().float()
    xa = x_adv.detach().float().to(xc.device)
    if xc.dim() == 3:
        xc = xc.unsqueeze(0)
        xa = xa.unsqueeze(0)

    delta = xa - xc
    # L0: tỷ lệ phần tử thay đổi > 1/255
    l0_ratio = (delta.abs() > (1.0 / 255.0)).flatten(1).float().mean(dim=1).mean().item()
    mean_linf = delta.abs().amax(dim=(1, 2, 3)).mean().item()
    mean_l2 = delta.flatten(1).norm(p=2, dim=1).mean().item()

    mse = delta.pow(2).flatten(1).mean(dim=1).clamp(min=1e-12)
    psnr = (10.0 * torch.log10(1.0 / mse)).mean().item()

    # Local SSIM
    c = xc.size(1)
    win_size = min(7, xc.size(2), xc.size(3))
    if win_size % 2 == 0:
        win_size = max(1, win_size - 1)
    window = _gaussian_window(win_size, 1.5, c, device=xc.device)
    pad = win_size // 2
    mu_x = F.conv2d(xc, window, padding=pad, groups=c)
    mu_y = F.conv2d(xa, window, padding=pad, groups=c)
    sigma_x2 = F.conv2d(xc * xc, window, padding=pad, groups=c) - mu_x.pow(2)
    sigma_y2 = F.conv2d(xa * xa, window, padding=pad, groups=c) - mu_y.pow(2)
    sigma_xy = F.conv2d(xc * xa, window, padding=pad, groups=c) - mu_x * mu_y

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.pow(2) + mu_y.pow(2) + c1) * (sigma_x2 + sigma_y2 + c2) + 1e-12
    )
    ssim = ssim_map.mean().item()

    return {
        "l0_pct": round(l0_ratio * 100.0, 2),
        "mean_linf": round(mean_linf, 5),
        "mean_l2": round(mean_l2, 4),
        "psnr_db": round(psnr, 2),
        "ssim": round(ssim, 4),
    }

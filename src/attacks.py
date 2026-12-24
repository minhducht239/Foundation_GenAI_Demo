import torch
import torch.nn.functional as F


def fgsm_attack(model, images, labels, eps=8 / 255, targeted: bool = False):
    """Fast Gradient Sign Method (1-step L_inf).
    Nếu targeted=True, `labels` là nhãn đích t và cập nhật theo hướng giảm loss tới t.
    """
    device = next(model.parameters()).device
    images = images.clone().detach().to(device)
    labels = labels.to(device)
    images.requires_grad = True

    outputs = model(images)
    loss = F.cross_entropy(outputs, labels)
    model.zero_grad()
    loss.backward()

    direction = -1.0 if targeted else 1.0
    adv_images = torch.clamp(images + direction * eps * images.grad.sign(), 0.0, 1.0)
    return adv_images.detach()


def bim_attack(model, images, labels, eps=8 / 255, alpha=2 / 255, steps=10, targeted: bool = False):
    """Basic Iterative Method (I-FGSM), hỗ trợ cả Untargeted và Targeted."""
    device = next(model.parameters()).device
    ori_images = images.clone().detach().to(device)
    adv_images = images.clone().detach().to(device)
    labels = labels.to(device)
    direction = -1.0 if targeted else 1.0

    for _ in range(steps):
        adv_images.requires_grad = True
        outputs = model(adv_images)
        loss = F.cross_entropy(outputs, labels)
        model.zero_grad()
        loss.backward()

        adv_images = adv_images + direction * alpha * adv_images.grad.sign()
        eta = torch.clamp(adv_images - ori_images, min=-eps, max=eps)
        adv_images = torch.clamp(ori_images + eta, min=0.0, max=1.0).detach()
    return adv_images


def pgd_attack(model, images, labels, eps=8 / 255, alpha=2 / 255, steps=10, targeted: bool = False):
    """Projected Gradient Descent (PGD L_inf với khởi tạo ngẫu nhiên), hỗ trợ Untargeted & Targeted."""
    device = next(model.parameters()).device
    ori_images = images.clone().detach().to(device)
    labels = labels.to(device)
    direction = -1.0 if targeted else 1.0

    adv_images = ori_images + torch.empty_like(ori_images).uniform_(-eps, eps)
    adv_images = torch.clamp(adv_images, 0.0, 1.0).detach()

    for _ in range(steps):
        adv_images.requires_grad = True
        outputs = model(adv_images)
        loss = F.cross_entropy(outputs, labels)
        model.zero_grad()
        loss.backward()

        adv_images = adv_images + direction * alpha * adv_images.grad.sign()
        eta = torch.clamp(adv_images - ori_images, min=-eps, max=eps)
        adv_images = torch.clamp(ori_images + eta, min=0.0, max=1.0).detach()
    return adv_images


def deepfool_attack_single(model, image, max_iter=20, overshoot=0.02, num_classes=10):
    model.eval()
    device = next(model.parameters()).device
    image = image.clone().detach().to(device)
    f_image = model(image.unsqueeze(0)).detach()[0]
    order = torch.argsort(f_image, descending=True)[:num_classes]
    label = order[0].item()

    pert_image = image.clone().detach()
    r_tot = torch.zeros_like(image)
    x = pert_image.unsqueeze(0).clone().detach().requires_grad_(True)
    fs = model(x)
    k_i = label

    for _ in range(max_iter):
        if k_i != label:
            break
        pert = float("inf")
        fs[0, label].backward(retain_graph=True)
        grad_orig = x.grad.data.clone()
        w = None

        for k in range(1, num_classes):
            x.grad.zero_()
            fs[0, order[k]].backward(retain_graph=True)
            cur_grad = x.grad.data.clone()

            w_k = cur_grad - grad_orig
            f_k = (fs[0, order[k]] - fs[0, label]).data
            norm_w = torch.norm(w_k.flatten())
            if norm_w == 0:
                continue
            pert_k = abs(f_k) / norm_w
            if pert_k < pert:
                pert = pert_k
                w = w_k

        if w is None:
            break
        r_i = (pert + 1e-4) * w / (torch.norm(w) + 1e-8)
        r_tot = r_tot + r_i[0]

        pert_image = torch.clamp(image + (1 + overshoot) * r_tot, 0.0, 1.0)
        x = pert_image.unsqueeze(0).clone().detach().requires_grad_(True)
        fs = model(x)
        k_i = fs.argmax(dim=1).item()

    return pert_image.detach()

import time
import torch
import torch.nn.functional as F
import torch.optim as optim

from src.attacks_extra import apply_backdoor_trigger


def _fast_pgd_for_train(model, images, labels, eps=8 / 255, alpha=2 / 255, steps=5, use_amp=False):
    """PGD tăng tốc bằng FP16 AMP trên GPU dành riêng cho vòng lặp PGD-AT."""
    ori = images.detach()
    adv = torch.clamp(ori + torch.empty_like(ori).uniform_(-eps, eps), 0.0, 1.0).detach()

    for _ in range(steps):
        adv.requires_grad_(True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            loss = F.cross_entropy(model(adv), labels)
        grad = torch.autograd.grad(loss, adv, only_inputs=True)[0]
        adv = adv.detach() + alpha * grad.sign()
        adv = torch.clamp(ori + torch.clamp(adv - ori, min=-eps, max=eps), 0.0, 1.0).detach()
    return adv


def train_model(
    model,
    loader,
    device,
    epochs: int = 10,
    lr: float = 0.05,
    momentum: float = 0.9,
    weight_decay: float = 5e-4,
    adv_train: bool = False,
    eps: float = 8 / 255,
    alpha: float = 2 / 255,
    steps: int = 5,
):
    device = torch.device(device)
    use_amp = device.type == "cuda"
    if use_amp:
        torch.backends.cudnn.benchmark = True

    model = model.to(device)
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    tag = "PGD-AT" if adv_train else "Standard"
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if adv_train:
                model.eval()
                images_in = _fast_pgd_for_train(
                    model, images, labels, eps=eps, alpha=alpha, steps=steps, use_amp=use_amp
                )
                model.train()
            else:
                images_in = images

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(images_in)
                loss = F.cross_entropy(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
        scheduler.step()
        dt = time.perf_counter() - t0
        print(
            f"[{tag}] Epoch {epoch}/{epochs} | Loss: {total_loss/total:.4f} | "
            f"Acc: {100*correct/total:.2f}% | {dt:.1f}s",
            flush=True,
        )
    return model


def train_distilled_model(
    teacher_model,
    student_model,
    loader,
    device,
    epochs: int = 10,
    lr: float = 0.05,
    momentum: float = 0.9,
    weight_decay: float = 5e-4,
    temperature: float = 100.0,
):
    """Defensive Distillation (Papernot et al. 2016 — Slide 37, Gradient Masking).
    Dùng FP16 AMP cho conv backbone và giữ bước chia nhiệt độ T ở FP32 để tránh underflow.
    """
    device = torch.device(device)
    use_amp = device.type == "cuda"
    if use_amp:
        torch.backends.cudnn.benchmark = True

    teacher_model = teacher_model.to(device)
    student_model = student_model.to(device)

    # Phase 1: Train Teacher at temperature T
    opt_t = optim.SGD(teacher_model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    sch_t = optim.lr_scheduler.CosineAnnealingLR(opt_t, T_max=epochs)
    scaler_t = torch.amp.GradScaler("cuda", enabled=use_amp)
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        teacher_model.train()
        total_loss, correct, total = 0.0, 0, 0
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            opt_t.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = teacher_model(images)
            # Giữ phép chia nhiệt độ T ở FP32 + nhân T giữ ổn định gradient
            loss = F.cross_entropy(logits.float() / temperature, labels) * temperature
            scaler_t.scale(loss).backward()
            scaler_t.step(opt_t)
            scaler_t.update()

            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
        sch_t.step()
        print(
            f"[Distill-Teacher T={temperature:.0f}] Epoch {epoch}/{epochs} | "
            f"Loss: {total_loss/total:.4f} | Acc: {100*correct/total:.2f}% | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    # Phase 2: Train Student on soft targets from Teacher at temperature T
    teacher_model.eval()
    opt_s = optim.SGD(student_model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    sch_s = optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=epochs)
    scaler_s = torch.amp.GradScaler("cuda", enabled=use_amp)
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        student_model.train()
        total_loss, correct, total = 0.0, 0, 0
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.no_grad():
                with torch.amp.autocast("cuda", enabled=use_amp):
                    t_logits = teacher_model(images)
                soft_targets = F.softmax(t_logits.float() / temperature, dim=1)

            opt_s.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                student_logits = student_model(images)
            log_probs_t = F.log_softmax(student_logits.float() / temperature, dim=1)
            loss = -(soft_targets * log_probs_t).sum(dim=1).mean() * temperature
            scaler_s.scale(loss).backward()
            scaler_s.step(opt_s)
            scaler_s.update()

            total_loss += loss.item() * labels.size(0)
            correct += (student_logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
        sch_s.step()
        print(
            f"[Distill-Student T={temperature:.0f}] Epoch {epoch}/{epochs} | "
            f"Loss: {total_loss/total:.4f} | Acc: {100*correct/total:.2f}% | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    return student_model


def train_backdoor_model(
    model,
    loader,
    device,
    epochs: int = 10,
    lr: float = 0.05,
    momentum: float = 0.9,
    weight_decay: float = 5e-4,
    poison_rate: float = 0.08,
    target_label: int = 0,
    patch_size: int = 4,
):
    """Huấn luyện BadNets Backdoor Model (Data Poisoning — Slide 15 & 17) có tăng tốc FP16 AMP."""
    device = torch.device(device)
    use_amp = device.type == "cuda"
    if use_amp:
        torch.backends.cudnn.benchmark = True

    model = model.to(device)
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            n_poison = max(1, int(round(images.size(0) * poison_rate)))
            perm = torch.randperm(images.size(0), device=device)[:n_poison]

            images = images.clone()
            labels = labels.clone()
            images[perm] = apply_backdoor_trigger(images[perm], patch_size=patch_size, value=1.0)
            labels[perm] = target_label

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(images)
                loss = F.cross_entropy(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
        scheduler.step()
        print(
            f"[Backdoor poison={poison_rate*100:.0f}% target={target_label}] "
            f"Epoch {epoch}/{epochs} | Loss: {total_loss/total:.4f} | "
            f"Acc: {100*correct/total:.2f}% | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )
    return model


def evaluate(model, loader, device, attack_fn=None, defense_fn=None):
    model.eval()
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if attack_fn is not None:
            images = attack_fn(model, images, labels)
        if defense_fn is not None:
            images = defense_fn(images)
        with torch.no_grad():
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return 100.0 * correct / total

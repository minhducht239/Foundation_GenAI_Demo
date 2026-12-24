import torch
import torch.nn.functional as F
import torch.optim as optim

from src.attacks import pgd_attack
from src.attacks_extra import apply_backdoor_trigger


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
    model = model.to(device)
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    tag = "PGD-AT" if adv_train else "Standard"
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if adv_train:
                model.eval()
                images_in = pgd_attack(model, images, labels, eps=eps, alpha=alpha, steps=steps)
                model.train()
            else:
                images_in = images

            optimizer.zero_grad()
            outputs = model(images_in)
            loss = F.cross_entropy(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
        scheduler.step()
        print(f"[{tag}] Epoch {epoch}/{epochs} | Loss: {total_loss/total:.4f} | Acc: {100*correct/total:.2f}%")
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
    Bước 1: Huấn luyện Teacher với Softmax nhiệt độ cao T.
    Bước 2: Huấn luyện Student bắt chước soft-labels F_T(x) ở nhiệt độ T.
    Khi suy luận ở T=1, logits được khuếch đại ~T lần -> Softmax bão hòa -> đạo hàm Softmax ~ 0.
    """
    teacher_model = teacher_model.to(device)
    student_model = student_model.to(device)

    # Phase 1: Train Teacher at temperature T
    opt_t = optim.SGD(teacher_model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    sch_t = optim.lr_scheduler.CosineAnnealingLR(opt_t, T_max=epochs)
    for epoch in range(1, epochs + 1):
        teacher_model.train()
        total_loss, correct, total = 0.0, 0, 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            opt_t.zero_grad()
            logits = teacher_model(images)
            # Nhân T để giữ biên độ gradient ổn định khi chia logits cho nhiệt độ T lớn
            loss = F.cross_entropy(logits / temperature, labels) * temperature
            loss.backward()
            opt_t.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
        sch_t.step()
        print(f"[Distill-Teacher T={temperature:.0f}] Epoch {epoch}/{epochs} | Loss: {total_loss/total:.4f} | Acc: {100*correct/total:.2f}%")

    # Phase 2: Train Student on soft targets from Teacher at temperature T
    teacher_model.eval()
    opt_s = optim.SGD(student_model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    sch_s = optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=epochs)
    for epoch in range(1, epochs + 1):
        student_model.train()
        total_loss, correct, total = 0.0, 0, 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            with torch.no_grad():
                soft_targets = F.softmax(teacher_model(images) / temperature, dim=1)

            opt_s.zero_grad()
            student_logits = student_model(images)
            log_probs_t = F.log_softmax(student_logits / temperature, dim=1)
            # Cross-entropy với soft targets ở nhiệt độ T (nhân T giữ chuẩn gradient)
            loss = -(soft_targets * log_probs_t).sum(dim=1).mean() * temperature
            loss.backward()
            opt_s.step()

            total_loss += loss.item() * labels.size(0)
            correct += (student_logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
        sch_s.step()
        print(f"[Distill-Student T={temperature:.0f}] Epoch {epoch}/{epochs} | Loss: {total_loss/total:.4f} | Acc: {100*correct/total:.2f}%")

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
    """Huấn luyện BadNets Backdoor Model (Data Poisoning — Slide 15 & 17).
    Chèn trigger vuông nhỏ vào `poison_rate` số mẫu huấn luyện và đổi nhãn thành `target_label`.
    """
    model = model.to(device)
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            n_poison = max(1, int(round(images.size(0) * poison_rate)))
            perm = torch.randperm(images.size(0), device=device)[:n_poison]

            images = images.clone()
            labels = labels.clone()
            images[perm] = apply_backdoor_trigger(images[perm], patch_size=patch_size, value=1.0)
            labels[perm] = target_label

            optimizer.zero_grad()
            outputs = model(images)
            loss = F.cross_entropy(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
        scheduler.step()
        print(
            f"[Backdoor poison={poison_rate*100:.0f}% target={target_label}] "
            f"Epoch {epoch}/{epochs} | Loss: {total_loss/total:.4f} | Acc: {100*correct/total:.2f}%"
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

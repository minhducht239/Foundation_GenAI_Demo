import torch
import torch.nn.functional as F
import torch.optim as optim

from src.attacks import pgd_attack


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

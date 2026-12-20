import torch.nn as nn
import torchvision


def build_model(num_classes: int = 10, small_input: bool = True):
    """ResNet18 chỉnh sửa cho ảnh nhỏ (32x32 như CIFAR-10) hoặc ảnh lớn."""
    model = torchvision.models.resnet18(weights=None)
    if small_input:
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

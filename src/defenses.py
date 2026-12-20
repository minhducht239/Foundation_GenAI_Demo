import torch
import torch.nn.functional as F


def feature_squeeze_bit_depth(images, bits: int = 4):
    levels = (2 ** bits) - 1
    return torch.round(images * levels) / levels


def spatial_smoothing(images, kernel_size: int = 3):
    pad = kernel_size // 2
    return F.avg_pool2d(images, kernel_size=kernel_size, stride=1, padding=pad)


def detect_by_feature_squeezing(model, images, threshold: float = 0.35, bits: int = 4):
    model.eval()
    with torch.no_grad():
        p_orig = F.softmax(model(images), dim=1)
        p_sq_bit = F.softmax(model(feature_squeeze_bit_depth(images, bits=bits)), dim=1)
        p_sq_blur = F.softmax(model(spatial_smoothing(images, kernel_size=3)), dim=1)

        diff_bit = torch.norm(p_orig - p_sq_bit, p=1, dim=1)
        diff_blur = torch.norm(p_orig - p_sq_blur, p=1, dim=1)
        max_diff = torch.max(diff_bit, diff_blur)
        is_adv = max_diff > threshold
    return is_adv, max_diff

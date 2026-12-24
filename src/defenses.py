import numpy as np
from scipy.stats import beta as beta_dist, norm
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Stage 3: Input Transformation / Purification Defenses
# ---------------------------------------------------------------------------

def feature_squeeze_bit_depth(images, bits: int = 4):
    """Nén độ sâu bit màu (Bit-depth Reduction)."""
    levels = (2 ** bits) - 1
    return torch.round(images * levels) / levels


def spatial_smoothing(images, kernel_size: int = 3):
    """Làm mịn không gian bằng bộ lọc trung bình (giữ tương thích ngược)."""
    pad = kernel_size // 2
    return F.avg_pool2d(images, kernel_size=kernel_size, stride=1, padding=pad)


def median_smoothing(images, kernel_size: int = 3):
    """Bộ lọc trung vị (Median Smoothing — chuẩn bài báo Xu et al. 2017 Feature Squeezing).
    Bảo toàn biên cạnh trên ảnh độ phân giải thấp (32x32) tốt hơn nhiều so với avg_pool2d.
    """
    b, c, h, w = images.shape
    pad = kernel_size // 2
    padded = F.pad(images, (pad, pad, pad, pad), mode="reflect")
    patches = padded.unfold(2, kernel_size, 1).unfold(3, kernel_size, 1)
    patches = patches.contiguous().view(b, c, h, w, kernel_size * kernel_size)
    return patches.median(dim=-1).values


def random_resize_pad(images, min_scale: float = 0.85, max_scale: float = 1.0):
    """Stage 3 Randomization Defense (Xie et al., ICLR 2018 — Slide 48 & Table 4 Slide 61).
    Co giãn kích thước ảnh ngẫu nhiên rồi đệm lại về kích thước gốc để phá cấu trúc nhiễu đối kháng.
    """
    b, c, h, w = images.shape
    scale = float(np.random.uniform(min_scale, max_scale))
    new_h = max(4, int(round(h * scale)))
    new_w = max(4, int(round(w * scale)))
    if new_h == h and new_w == w:
        return images

    resized = F.interpolate(images, size=(new_h, new_w), mode="bilinear", align_corners=False)
    pad_top = int(np.random.randint(0, h - new_h + 1))
    pad_bottom = h - new_h - pad_top
    pad_left = int(np.random.randint(0, w - new_w + 1))
    pad_right = w - new_w - pad_left
    return F.pad(resized, (pad_left, pad_right, pad_top, pad_bottom), mode="reflect")


# ---------------------------------------------------------------------------
# Stage 5: Adversarial Example Detection (Calibrated Feature Squeezing + Consistency)
# ---------------------------------------------------------------------------

def feature_squeezing_scores(model, images, bits: int = 4, use_median: bool = True, use_blur: bool = False):
    """Tính điểm bất nhất L1 của Feature Squeezing.
    Mặc định dùng Bit-depth Reduction + Median Smoothing (thay vì avg_pool2d quá mờ trên 32x32).
    """
    model.eval()
    with torch.no_grad():
        p_orig = F.softmax(model(images), dim=1)
        diffs = []

        p_sq_bit = F.softmax(model(feature_squeeze_bit_depth(images, bits=bits)), dim=1)
        diffs.append(torch.norm(p_orig - p_sq_bit, p=1, dim=1))

        if use_median:
            # Dùng kernel 2x2 trên ảnh rất nhỏ (<=32) hoặc 3x3 trên ảnh lớn để giữ độ nét ảnh sạch
            k = 2 if min(images.shape[-2:]) <= 32 else 3
            if k == 2:
                # 2x2 median nhẹ bằng pad phản chiếu 1 phía
                padded = F.pad(images, (0, 1, 0, 1), mode="reflect")
                b, c, h, w = images.shape
                patches = padded.unfold(2, 2, 1).unfold(3, 2, 1).contiguous().view(b, c, h, w, 4)
                squeezed = patches.median(dim=-1).values
            else:
                squeezed = median_smoothing(images, kernel_size=3)
            p_sq_med = F.softmax(model(squeezed), dim=1)
            diffs.append(torch.norm(p_orig - p_sq_med, p=1, dim=1))

        if use_blur:
            p_sq_blur = F.softmax(model(spatial_smoothing(images, kernel_size=3)), dim=1)
            diffs.append(torch.norm(p_orig - p_sq_blur, p=1, dim=1))

        max_diff = torch.stack(diffs, dim=0).max(dim=0).values
    return max_diff


def detect_by_feature_squeezing(
    model,
    images,
    threshold: float = 0.35,
    bits: int = 4,
    use_median: bool = True,
    use_blur: bool = False,
):
    """Phát hiện mẫu đối kháng bằng Feature Squeezing (cải tiến chống FPR cao)."""
    scores = feature_squeezing_scores(model, images, bits=bits, use_median=use_median, use_blur=use_blur)
    is_adv = scores > threshold
    return is_adv, scores


def calibrate_detector_threshold(
    model,
    clean_images,
    target_fpr: float = 0.05,
    bits: int = 4,
    use_median: bool = True,
    use_blur: bool = False,
):
    """Hiệu chuẩn ngưỡng phát hiện tự động trên tập ảnh sạch sao cho FPR <= target_fpr."""
    scores = feature_squeezing_scores(
        model, clean_images, bits=bits, use_median=use_median, use_blur=use_blur
    )
    q = float(np.clip(1.0 - target_fpr, 0.0, 1.0))
    return float(torch.quantile(scores.float(), q).item())


@torch.no_grad()
def detect_by_random_noise_consistency(model, images, sigma: float = 0.03, n_samples: int = 10, threshold: float = 0.35):
    """Stage 5: Prediction Consistency Detector (Huang et al. 2019 / Slide 52).
    Mẫu đối kháng nằm sát biên quyết định nên rất nhạy cảm với nhiễu Gaussian ngẫu nhiên nhỏ.
    """
    model.eval()
    p_orig = F.softmax(model(images), dim=1)
    diffs = []
    for _ in range(n_samples):
        noisy = torch.clamp(images + torch.randn_like(images) * sigma, 0.0, 1.0)
        p_noisy = F.softmax(model(noisy), dim=1)
        diffs.append(torch.norm(p_orig - p_noisy, p=1, dim=1))
    mean_diff = torch.stack(diffs, dim=0).mean(dim=0)
    return mean_diff > threshold, mean_diff


# ---------------------------------------------------------------------------
# Stage 1: Robustness Certification (Randomized Smoothing — Cohen et al. 2019)
# ---------------------------------------------------------------------------

@torch.no_grad()
def randomized_smoothing_certify(
    model,
    image: torch.Tensor,
    sigma: float = 0.12,
    n0: int = 20,
    n: int = 100,
    alpha: float = 0.001,
    batch_size: int = 64,
):
    """Chứng nhận bán kính an toàn L2 bằng Randomized Smoothing (Stage 1 APT).
    Trả về dict: pred_class, p_a_lower, certified_radius_l2, abstained.
    """
    model.eval()
    device = next(model.parameters()).device
    x = image.detach().to(device)
    if x.dim() == 3:
        x = x.unsqueeze(0)

    def sample_counts(num_samples: int):
        counts = None
        remaining = num_samples
        while remaining > 0:
            bs = min(batch_size, remaining)
            noise = torch.randn((bs, *x.shape[1:]), device=device) * sigma
            noisy_x = torch.clamp(x.expand(bs, -1, -1, -1) + noise, 0.0, 1.0)
            preds = model(noisy_x).argmax(dim=1)
            if counts is None:
                num_classes = model(x).shape[1]
                counts = torch.zeros(num_classes, dtype=torch.long, device=device)
            counts += torch.bincount(preds, minlength=counts.numel())
            remaining -= bs
        return counts.cpu().numpy()

    counts0 = sample_counts(n0)
    c_hat = int(np.argmax(counts0))

    counts = sample_counts(n)
    k_a = int(counts[c_hat])
    # Clopper-Pearson one-sided lower confidence bound cho xác suất p_A
    p_a_lower = 0.0 if k_a == 0 else float(beta_dist.ppf(alpha, k_a, n - k_a + 1))

    if p_a_lower > 0.5:
        radius = float(sigma * norm.ppf(p_a_lower))
        abstained = False
    else:
        radius = 0.0
        abstained = True

    return {
        "pred_class": c_hat,
        "p_a_lower": round(p_a_lower, 4),
        "certified_radius_l2": round(radius, 4),
        "abstained": abstained,
    }


# ---------------------------------------------------------------------------
# Defense-in-Depth Pipeline (Stage 2 + Stage 3 + Stage 5 — Slide 58)
# ---------------------------------------------------------------------------

class DefenseInDepthPipeline:
    """Kết hợp đa tầng theo vòng đời APT (Zhou et al. 2022, Slide 58):
    - Stage 2 (Anti-Crafting): Mô hình nền đã huấn luyện bền vững (PGD-AT).
    - Stage 3 (Purification): Tiền xử lý đầu vào (Random Resize & Pad / Bit-depth).
    - Stage 5 (Detection): Bộ phát hiện Feature Squeezing đã hiệu chuẩn ngưỡng -> từ chối mẫu nhiễu.
    """

    def __init__(
        self,
        model,
        purify_fn=None,
        detect_threshold: float = 0.35,
        bits: int = 4,
        use_median: bool = True,
        purify_repeats: int = 1,
    ):
        self.model = model
        self.purify_fn = purify_fn
        self.detect_threshold = detect_threshold
        self.bits = bits
        self.use_median = use_median
        self.purify_repeats = purify_repeats

    @torch.no_grad()
    def predict(self, images):
        self.model.eval()
        is_adv, scores = detect_by_feature_squeezing(
            self.model,
            images,
            threshold=self.detect_threshold,
            bits=self.bits,
            use_median=self.use_median,
        )

        if self.purify_fn is not None:
            prob_sum = None
            for _ in range(max(1, self.purify_repeats)):
                x_pur = self.purify_fn(images)
                p = F.softmax(self.model(x_pur), dim=1)
                prob_sum = p if prob_sum is None else (prob_sum + p)
            probs = prob_sum / max(1, self.purify_repeats)
        else:
            probs = F.softmax(self.model(images), dim=1)

        preds = probs.argmax(dim=1)
        return preds, is_adv, scores, probs

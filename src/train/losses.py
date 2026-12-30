"""Loss 1 (Dice + BCE, trọng số 1:1) và độ đo theo từng ảnh cho Logit Map."""
import torch
import torch.nn.functional as F


def dice_loss(logits, target, eps=1.0):
    """Soft Dice theo từng ảnh rồi lấy trung bình. logits, target: [B, 1, H, W]."""
    p = torch.sigmoid(logits.float()).flatten(1)
    t = target.float().flatten(1)
    inter = (p * t).sum(1)
    return (1.0 - (2.0 * inter + eps) / (p.sum(1) + t.sum(1) + eps)).mean()


def loss1(logits, target):
    """Loss 1 = Dice + BCE. Tính ở fp32 để ổn định khi chạy fp16."""
    logits, target = logits.float(), target.float()
    return dice_loss(logits, target) + F.binary_cross_entropy_with_logits(logits, target)


@torch.no_grad()
def dice_iou_per_image(pred, gt, eps=1e-7):
    """pred, gt: bool [N, H, W] -> (dice [N], iou [N]). Cùng công thức với script Bước 2."""
    inter = (pred & gt).flatten(1).sum(1).float()
    p = pred.flatten(1).sum(1).float()
    g = gt.flatten(1).sum(1).float()
    return (2 * inter + eps) / (p + g + eps), (inter + eps) / (p + g - inter + eps)

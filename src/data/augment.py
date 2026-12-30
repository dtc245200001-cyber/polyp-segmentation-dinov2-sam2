"""Tiền xử lý và tăng cường dữ liệu cho Giai đoạn 1 (không phụ thuộc torch, kiểm thử được riêng).

Mọi phép biến đổi hình học áp dụng ĐỒNG BỘ cho ảnh và mask. Ảnh ra 518×518 (DINOv2),
mask ra 256×256 (Logit Map của Adapter). Resize thẳng về hình vuông (không giữ tỉ lệ), theo CLAUDE.md.
"""
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def random_crop_box(w, h, mask_bool, rng, scale=(0.6, 1.0), ratio=(0.8, 1.25), keep=0.8, tries=10):
    """Chọn khung cắt ngẫu nhiên nhưng giữ lại >= keep phần polyp (tránh cắt mất polyp)."""
    total = float(mask_bool.sum())
    for _ in range(tries):
        s, r = rng.uniform(*scale), rng.uniform(*ratio)
        cw, ch = int(round((s * w * h * r) ** 0.5)), int(round((s * w * h / r) ** 0.5))
        if cw > w or ch > h or cw < 16 or ch < 16:
            continue
        x0, y0 = rng.randint(0, w - cw), rng.randint(0, h - ch)
        if total == 0 or mask_bool[y0:y0 + ch, x0:x0 + cw].sum() >= keep * total:
            return (x0, y0, x0 + cw, y0 + ch)
    return (0, 0, w, h)


def to_arrays(img, msk, img_size=518, mask_size=256):
    """PIL ảnh RGB + PIL mask xám -> (ảnh float32 CHW đã chuẩn hóa, mask float32 1×H×W giá trị 0/1)."""
    img = img.resize((img_size, img_size), Image.BICUBIC)
    msk = msk.resize((mask_size, mask_size), Image.BILINEAR)
    x = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    y = (np.asarray(msk) > 127).astype(np.float32)
    return x.transpose(2, 0, 1).copy(), y[None].copy()


def prepare_eval(img, msk, img_size=518, mask_size=256):
    return to_arrays(img, msk, img_size, mask_size)


def augment_pair(img, msk, rng, img_size=518, mask_size=256):
    """Tăng cường đồng bộ: cắt ngẫu nhiên (giữ polyp), lật ngang/dọc, xoay bội số 90°, đổi màu, làm mờ nhẹ."""
    m = np.asarray(msk) > 127
    if rng.random() < 0.8:
        box = random_crop_box(img.size[0], img.size[1], m, rng)
        img, msk = img.crop(box), msk.crop(box)
    if rng.random() < 0.5:
        img, msk = img.transpose(Image.FLIP_LEFT_RIGHT), msk.transpose(Image.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        img, msk = img.transpose(Image.FLIP_TOP_BOTTOM), msk.transpose(Image.FLIP_TOP_BOTTOM)
    k = rng.randint(0, 3)
    if k:
        img, msk = img.rotate(90 * k, expand=True), msk.rotate(90 * k, expand=True)
    # chỉ đổi màu ảnh, không đụng mask
    for enh in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        if rng.random() < 0.8:
            img = enh(img).enhance(rng.uniform(0.75, 1.25))
    if rng.random() < 0.2:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.1, 1.2)))
    return to_arrays(img, msk, img_size, mask_size)


def make_rng(seed, epoch, index):
    """RNG riêng cho từng (epoch, ảnh): tái lập được và khác nhau giữa các epoch."""
    return random.Random(seed * 1_000_003 + epoch * 7_919 + index)

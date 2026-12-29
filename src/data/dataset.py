"""Bước 1 — Dataset đọc ảnh PraNet theo danh sách split.

Mỗi mẫu trả về dict:
  image : uint8  [H, W, 3]  RGB, kích thước gốc (chưa resize, chưa chuẩn hóa)
  mask  : uint8  [H, W]     0/1, nhị phân hóa bằng mask > 127
  boxes : float32 [N, 4]    x1, y1, x2, y2 theo khung ảnh gốc; mỗi thành phần
                            liên thông (8-lân cận) của mask một box, sau khi bỏ thành
                            phần nhỏ hơn min_area_frac (mặc định 0,05%) của diện tích ảnh; x2, y2 là biên
                            ngoài (không bao gồm), nên rộng = x2 - x1.
  name  : str               tên file ảnh
Resize, augmentation và chuẩn hóa làm ở các bước sau, không làm ở đây.
"""
import os

import numpy as np
from PIL import Image
from scipy import ndimage
from torch.utils.data import Dataset

_EIGHT = np.ones((3, 3), dtype=int)


def mask_to_boxes(mask, min_area_frac=0.0005):
    """mask 0/1 [H, W] -> (boxes [N, 4] float32, areas [N] int).

    Bỏ thành phần có diện tích < min_area_frac * (H*W) để loại điểm nhiễu lẻ
    trong mask (nhiều mask có điểm 1 pixel). Thành phần lớn nhất luôn được giữ.
    Truyền min_area_frac=0 để lấy mọi thành phần.
    """
    lab, n = ndimage.label(mask, structure=_EIGHT)
    found = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        ys, xs = sl
        found.append((int((lab[sl] == i).sum()), [xs.start, ys.start, xs.stop, ys.stop]))
    if not found:
        return np.zeros((0, 4), dtype=np.float32), np.zeros(0, dtype=int)
    thr = min_area_frac * mask.size
    top = max(a for a, _ in found)
    keep = [(a, b) for a, b in found if a >= thr or a == top]
    return np.array([b for _, b in keep], dtype=np.float32), np.array([a for a, _ in keep], dtype=int)


def read_list(path):
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


class PolypDataset(Dataset):
    def __init__(self, root, list_file, min_area_frac=0.0005):
        """root: thư mục chứa image/ và masks/. list_file: train_list.txt hoặc val_list.txt."""
        self.img_dir = os.path.join(root, "image")
        self.msk_dir = os.path.join(root, "masks")
        self.names = read_list(list_file)
        self.min_area_frac = min_area_frac
        for n in self.names:
            if not os.path.exists(os.path.join(self.img_dir, n)):
                raise FileNotFoundError(f"Thiếu ảnh {n} trong {self.img_dir}")
            if not os.path.exists(os.path.join(self.msk_dir, n)):
                raise FileNotFoundError(f"Thiếu mask {n} trong {self.msk_dir}")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        image = np.array(Image.open(os.path.join(self.img_dir, n)).convert("RGB"), dtype=np.uint8)
        mask = (np.array(Image.open(os.path.join(self.msk_dir, n)).convert("L")) > 127).astype(np.uint8)
        if image.shape[:2] != mask.shape:
            raise ValueError(f"Ảnh và mask khác kích thước ở {n}: {image.shape[:2]} vs {mask.shape}")
        boxes, _ = mask_to_boxes(mask, self.min_area_frac)
        return {"image": image, "mask": mask, "boxes": boxes, "name": n}


def collate_keep_list(batch):
    """Dùng khi cần DataLoader: giữ nguyên danh sách vì kích thước ảnh và số box khác nhau."""
    return batch

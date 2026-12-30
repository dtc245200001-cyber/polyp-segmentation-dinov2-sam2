"""Dataset cho Bước 3 (Giai đoạn 1): ảnh 518×518 cho DINOv2, mask 256×256 cho Logit Map.

train=True : tăng cường đồng bộ ảnh/mask (xem augment.py); RNG theo (seed, epoch, chỉ số ảnh) nên tái lập được.
train=False: chỉ resize và chuẩn hóa (dùng cho val).
Gọi set_epoch(epoch) đầu mỗi epoch để phép tăng cường khác nhau giữa các epoch.
"""
import os

import torch
from PIL import Image
from torch.utils.data import Dataset

from src.data.augment import augment_pair, make_rng, prepare_eval
from src.data.dataset import read_list


class Stage1Dataset(Dataset):
    def __init__(self, image_dir, mask_dir, list_file, train, seed=42, img_size=518, mask_size=256, limit=0):
        self.image_dir, self.mask_dir = image_dir, mask_dir
        self.names = read_list(list_file)
        if limit:
            self.names = self.names[:limit]
        self.train, self.seed = train, seed
        self.img_size, self.mask_size = img_size, mask_size
        self.epoch = 0
        for n in self.names:
            for d in (image_dir, mask_dir):
                if not os.path.exists(os.path.join(d, n)):
                    raise FileNotFoundError(f"Thiếu file {n} trong {d}")

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        n = self.names[i]
        img = Image.open(os.path.join(self.image_dir, n)).convert("RGB")
        msk = Image.open(os.path.join(self.mask_dir, n)).convert("L")
        if self.train:
            x, y = augment_pair(img, msk, make_rng(self.seed, self.epoch, i), self.img_size, self.mask_size)
        else:
            x, y = prepare_eval(img, msk, self.img_size, self.mask_size)
        return torch.from_numpy(x), torch.from_numpy(y), n

"""Kiểm tra Dataset và thống kê mask. Chỉ đọc dữ liệu; chỉ ghi ảnh vào --out_dir.

Chạy (PowerShell, một dòng):
python check_dataset.py --train_root "D:\\...\\TrainDataset\\TrainDataset" --list splits\\train_list.txt --out_dir outputs\\check_step1
Chạy lại với --list splits\\val_list.txt để kiểm tra tập val.
"""
import argparse
import os
import random

import numpy as np
from PIL import Image, ImageDraw

from dataset import PolypDataset, mask_to_boxes

ap = argparse.ArgumentParser()
ap.add_argument("--train_root", required=True)
ap.add_argument("--list", required=True)
ap.add_argument("--out_dir", required=True)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--n_each", type=int, default=5)
a = ap.parse_args()

random.seed(a.seed)
np.random.seed(a.seed)
os.makedirs(a.out_dir, exist_ok=True)
ds = PolypDataset(a.train_root, a.list)
print(f"[1] số ảnh trong danh sách: {len(ds)}")


n_raw, n_kept, min_kept_pct, bad, tiny = [], [], [], 0, 0
for i in range(len(ds)):
    s = ds[i]
    h, w = s["mask"].shape
    b = s["boxes"]
    _, raw_areas = mask_to_boxes(s["mask"], 0)
    _, kept_areas = mask_to_boxes(s["mask"], ds.min_area_frac)
    tiny += int((raw_areas < 20).sum())
    n_raw.append(len(raw_areas))
    n_kept.append(len(b))
    min_kept_pct.append(100.0 * kept_areas.min() / (h * w))
    # mask chỉ 0/1, box nằm trong ảnh, có box, và khớp số thành phần sau lọc
    ok = set(np.unique(s["mask"])) <= {0, 1} and len(b) > 0 and len(b) == len(kept_areas)
    ok = ok and (b[:, 0] >= 0).all() and (b[:, 1] >= 0).all() and (b[:, 2] <= w).all() and (b[:, 3] <= h).all()
    ok = ok and (b[:, 2] > b[:, 0]).all() and (b[:, 3] > b[:, 1]).all()
    bad += not ok
print(f"[2] ảnh vi phạm kiểm tra (mask 0/1, box trong ảnh, có box): {bad}")
n_raw, n_kept = np.array(n_raw), np.array(n_kept)
dist = lambda n: " | ".join(f"{k}: {(n == k).sum()}" for k in (1, 2, 3)) + f" | 4+: {(n >= 4).sum()}"
print(f"[3] số thành phần liên thông mỗi mask, CHƯA lọc nhiễu: {dist(n_raw)}")
print(f"    điểm nhiễu < 20 pixel trong toàn tập: {tiny}")
print(f"    SAU khi lọc (< {100 * ds.min_area_frac:.3f}% diện tích ảnh): {dist(n_kept)}")
q = np.percentile(min_kept_pct, [0, 5, 25, 50, 75, 95])
print("    diện tích thành phần nhỏ nhất còn lại (% ảnh), phân vị 0/5/25/50/75/95: " + " / ".join(f"{v:.3f}" for v in q))
n_comp = n_kept

# Chọn ảnh minh họa: ưu tiên ảnh nhiều thành phần
is_cvc = [n[:-4].isdigit() for n in ds.names]
pick = []
for flag in (False, True):
    idx = [i for i, f in enumerate(is_cvc) if f == flag]
    multi = [i for i in idx if n_comp[i] >= 2]
    random.shuffle(multi)
    rest = [i for i in idx if i not in multi]
    random.shuffle(rest)
    pick += (multi[: max(1, a.n_each // 2)] + rest)[: a.n_each]

tiles = []
for i in pick:
    s = ds[i]
    img = s["image"].astype(np.float32)
    m = s["mask"].astype(bool)
    img[m] = 0.55 * img[m] + 0.45 * np.array([255, 0, 0])
    pil = Image.fromarray(img.astype(np.uint8))
    d = ImageDraw.Draw(pil)
    for x1, y1, x2, y2 in s["boxes"]:
        d.rectangle([x1, y1, x2 - 1, y2 - 1], outline=(255, 255, 0), width=3)
    pil.thumbnail((300, 300))
    tile = Image.new("RGB", (300, 330), (255, 255, 255))
    tile.paste(pil, (0, 0))
    ImageDraw.Draw(tile).text((2, 305), f"{s['name']} ({len(s['boxes'])} box)", fill=(0, 0, 0))
    tiles.append(tile)
cols = a.n_each
rows = (len(tiles) + cols - 1) // cols
sheet = Image.new("RGB", (300 * cols, 330 * rows), (255, 255, 255))
for k, t in enumerate(tiles):
    sheet.paste(t, (300 * (k % cols), 330 * (k // cols)))
out = os.path.join(a.out_dir, "overlay_" + os.path.splitext(os.path.basename(a.list))[0] + ".png")
sheet.save(out)
print(f"[4] đã lưu ảnh minh họa ({len(tiles)} ảnh; hàng trên Kvasir, hàng dưới ClinicDB): {out}")

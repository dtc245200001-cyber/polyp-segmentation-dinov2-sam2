import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

# Cho phép import từ src/data/dataset.py
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.data.dataset import mask_to_boxes, read_list


def compute_metrics(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    dice = (2.0 * inter + 1e-7) / (pred.sum() + gt.sum() + 1e-7)
    iou = (inter + 1e-7) / (np.logical_or(pred, gt).sum() + 1e-7)
    return float(dice), float(iou)


def find_dir(base, candidates):
    for c in candidates:
        p = os.path.join(base, c)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Không tìm thấy thư mục hợp lệ trong {base}: {candidates}")


def eval_split(predictor, device, name, img_dir, msk_dir, file_list=None):
    if file_list is None:
        names = sorted([f for f in os.listdir(img_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))])
    else:
        names = read_list(file_list)

    dices, ious = [], []
    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
        for n in tqdm(names, desc=name):
            img = np.array(Image.open(os.path.join(img_dir, n)).convert("RGB"), dtype=np.uint8)
            gt = (np.array(Image.open(os.path.join(msk_dir, n)).convert("L")) > 127).astype(np.uint8)
            boxes, _ = mask_to_boxes(gt, min_area_frac=0.0005)
            if len(boxes) == 0:
                continue

            predictor.set_image(img)
            masks, _, _ = predictor.predict(box=boxes, multimask_output=False)
            if masks.ndim == 4:
                pred = (masks[:, 0] > 0.0).any(axis=0)
            else:
                pred = (masks > 0.0).any(axis=0)

            d, j = compute_metrics(pred, gt)
            dices.append(d)
            ious.append(j)

    return {
        "n_images": len(dices),
        "mDice": round(float(np.mean(dices)) * 100, 2),
        "mIoU": round(float(np.mean(ious)) * 100, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=".")
    ap.add_argument("--val_list", default="splits/val_list.txt")
    ap.add_argument("--ckpt", default="checkpoints/sam2.1_hiera_small.pt")
    ap.add_argument("--cfg", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    ap.add_argument("--out_dir", default="outputs/step2_zeroshot")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Đang chạy SAM 2 Zero-shot trên thiết bị: {device}")

    sam2_model = build_sam2(a.cfg, a.ckpt, device=device)
    predictor = SAM2ImagePredictor(sam2_model)

    results = {}

    # 1. Đánh giá trên tập Validation (171 ảnh)
    train_base = find_dir(a.data_root, ["TrainDataset/TrainDataset", "TrainDataset"])
    results["Val (171)"] = eval_split(
        predictor, device, "Val",
        os.path.join(train_base, "image"),
        os.path.join(train_base, "masks"),
        a.val_list,
    )

    # 2. Đánh giá trên 5 tập Test chuẩn PraNet
    test_base = find_dir(a.data_root, ["TestDataset/TestDataset", "TestDataset"])
    for ts in ["Kvasir", "CVC-ClinicDB", "CVC-300", "CVC-ColonDB", "ETIS-LaribPolypDB"]:
        ts_dir = os.path.join(test_base, ts)
        img_dir = find_dir(ts_dir, ["images", "image"])
        msk_dir = os.path.join(ts_dir, "masks")
        results[ts] = eval_split(predictor, device, ts, img_dir, msk_dir)

    print("\n=== KẾT QUẢ BƯỚC 2: SAM 2 ZERO-SHOT + GT BOX (CẬN TRÊN) ===")
    print(f"{'Dataset':<20} | {'Số ảnh':>6} | {'mDice (%)':>10} | {'mIoU (%)':>10}")
    print("-" * 55)
    for k, v in results.items():
        print(f"{k:<20} | {v['n_images']:>6} | {v['mDice']:>10.2f} | {v['mIoU']:>10.2f}")

    out_path = os.path.join(a.out_dir, "sam2_zeroshot_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nĐã lưu kết quả tại: {out_path}")


if __name__ == "__main__":
    main()
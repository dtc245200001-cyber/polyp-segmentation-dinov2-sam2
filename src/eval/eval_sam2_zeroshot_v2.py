"""Bước 2 — SAM 2 zero-shot (đóng băng) + GT box = mốc cận trên của khâu phân đoạn.

Bản v2: giữ nguyên cách tính và khóa JSON của bản cũ, thêm:
  - per_image.csv: điểm từng ảnh (dataset, name, n_boxes, gt_area_pct, dice, iou; đơn vị %)
  - điểm tách theo số box (1 box / từ 2 box trở lên) cho từng tập
  - ảnh các ca tệ nhất (Dice thấp nhất) ở các tập chọn: failures_<tập>.png
  - trung bình 5 tập test theo hai cách: trung bình các tập, và trung bình theo số ảnh
  - số ảnh bị bỏ qua (không có box)
Chỉ đọc dữ liệu; không dùng test để chọn bất cứ thứ gì.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.data.dataset import mask_to_boxes, read_list

TEST_SETS = ["Kvasir", "CVC-ClinicDB", "CVC-300", "CVC-ColonDB", "ETIS-LaribPolypDB"]


def compute_metrics(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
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


def summarize(rows):
    return {
        "n_images": len(rows),
        "mDice": round(float(np.mean([r["dice"] for r in rows])) * 100, 2) if rows else None,
        "mIoU": round(float(np.mean([r["iou"] for r in rows])) * 100, 2) if rows else None,
    }


def make_failure_tile(img, gt, pred, boxes, title, width=360):
    left = Image.fromarray(img)
    d = ImageDraw.Draw(left)
    for x1, y1, x2, y2 in boxes:
        d.rectangle([x1, y1, x2 - 1, y2 - 1], outline=(255, 255, 0), width=3)
    over = img.copy()
    edge = lambda m: m & ~ndimage.binary_erosion(m, iterations=2)
    over[edge(gt.astype(bool))] = (0, 255, 0)      # GT: xanh lá
    over[edge(pred.astype(bool))] = (255, 0, 0)    # SAM 2: đỏ
    right = Image.fromarray(over)
    h = int(left.height * width / left.width)
    left, right = left.resize((width, h)), right.resize((width, h))
    tile = Image.new("RGB", (2 * width, h + 24), (255, 255, 255))
    tile.paste(left, (0, 0))
    tile.paste(right, (width, 0))
    ImageDraw.Draw(tile).text((4, h + 6), title, fill=(0, 0, 0))
    return tile


def eval_split(predictor, name, img_dir, msk_dir, file_list=None, n_fail=0):
    """Trả về (danh sách dòng từng ảnh, số ảnh bỏ qua, các ca tệ nhất). Gọi trong inference_mode."""
    if file_list is None:
        names = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    else:
        names = read_list(file_list)
    rows, skipped, worst = [], 0, []
    for n in names:
        img = np.array(Image.open(os.path.join(img_dir, n)).convert("RGB"), dtype=np.uint8)
        gt = (np.array(Image.open(os.path.join(msk_dir, n)).convert("L")) > 127).astype(np.uint8)
        boxes, _ = mask_to_boxes(gt, min_area_frac=0.0005)
        if len(boxes) == 0:
            skipped += 1
            continue
        predictor.set_image(img)
        masks, _, _ = predictor.predict(box=boxes, multimask_output=False)
        masks = np.asarray(masks)
        pred = (masks[:, 0] > 0.0).any(axis=0) if masks.ndim == 4 else (masks > 0.0).any(axis=0)
        d, j = compute_metrics(pred, gt)
        rows.append({"dataset": name, "name": n, "n_boxes": len(boxes),
                     "gt_area_pct": round(100.0 * float(gt.sum()) / gt.size, 3),
                     "dice": d, "iou": j})
        if n_fail:
            worst.append((d, n, img, gt, pred, boxes))
            worst.sort(key=lambda t: t[0])
            worst = worst[:n_fail]
    return rows, skipped, worst


def main():
    import torch
    from tqdm import tqdm  # noqa: F401  (giữ để tương thích môi trường cũ)
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=".")
    ap.add_argument("--val_list", default="splits/val_list.txt")
    ap.add_argument("--ckpt", default="checkpoints/sam2.1_hiera_small.pt")
    ap.add_argument("--cfg", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    ap.add_argument("--out_dir", default="outputs/step2_zeroshot")
    ap.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "off"],
                    help="giữ bf16 để tái lập lần chạy trước")
    ap.add_argument("--fail_sets", nargs="*", default=["CVC-ColonDB", "ETIS-LaribPolypDB"])
    ap.add_argument("--n_fail", type=int, default=5)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Thiết bị: {device} | amp: {a.amp}")
    predictor = SAM2ImagePredictor(build_sam2(a.cfg, a.ckpt, device=device))

    jobs = []
    train_base = find_dir(a.data_root, ["TrainDataset/TrainDataset", "TrainDataset"])
    jobs.append(("Val (171)", os.path.join(train_base, "image"), os.path.join(train_base, "masks"), a.val_list))
    test_base = find_dir(a.data_root, ["TestDataset/TestDataset", "TestDataset"])
    for ts in TEST_SETS:
        ts_dir = os.path.join(test_base, ts)
        jobs.append((ts, find_dir(ts_dir, ["images", "image"]), os.path.join(ts_dir, "masks"), None))

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(a.amp)
    all_rows, results, skipped_total, fails = [], {}, {}, {}
    for name, img_dir, msk_dir, lst in jobs:
        nf = a.n_fail if name in a.fail_sets else 0
        with torch.inference_mode(), torch.autocast(device, dtype=amp_dtype, enabled=amp_dtype is not None):
            rows, skipped, worst = eval_split(predictor, name, img_dir, msk_dir, lst, nf)
        all_rows += rows
        skipped_total[name] = skipped
        res = summarize(rows)
        res["n_skipped_no_box"] = skipped
        res["by_boxes"] = {"1_box": summarize([r for r in rows if r["n_boxes"] == 1]),
                           "2plus_box": summarize([r for r in rows if r["n_boxes"] >= 2])}
        results[name] = res
        if worst:
            fails[name] = worst
        print(f"{name}: {res['n_images']} ảnh, mDice {res['mDice']}")

    test_res = [results[k] for k in TEST_SETS]
    n_tot = sum(r["n_images"] for r in test_res)
    results["_mean_5_test"] = {
        "mean_of_sets": {"mDice": round(float(np.mean([r["mDice"] for r in test_res])), 2),
                         "mIoU": round(float(np.mean([r["mIoU"] for r in test_res])), 2)},
        "weighted_by_images": {"n_images": n_tot,
                               "mDice": round(sum(r["n_images"] * r["mDice"] for r in test_res) / n_tot, 2),
                               "mIoU": round(sum(r["n_images"] * r["mIoU"] for r in test_res) / n_tot, 2)},
    }

    print("\n=== BƯỚC 2: SAM 2 ZERO-SHOT + GT BOX (mốc cận trên) ===")
    print(f"{'Dataset':<20}|{'Số ảnh':>7}|{'mDice':>7}|{'mIoU':>7}|{'1 box (n, mDice)':>20}|{'2+ box (n, mDice)':>20}|{'bỏ qua':>7}")
    for k, v in results.items():
        if k.startswith("_"):
            continue
        b1, b2 = v["by_boxes"]["1_box"], v["by_boxes"]["2plus_box"]
        print(f"{k:<20}|{v['n_images']:>7}|{v['mDice']:>7.2f}|{v['mIoU']:>7.2f}|"
              f"{b1['n_images']:>8}, {b1['mDice'] if b1['mDice'] is not None else '-':>8}|"
              f"{b2['n_images']:>8}, {b2['mDice'] if b2['mDice'] is not None else '-':>8}|{v['n_skipped_no_box']:>7}")
    m = results["_mean_5_test"]
    print(f"Trung bình 5 tập test: theo tập {m['mean_of_sets']} | theo số ảnh {m['weighted_by_images']}")

    with open(os.path.join(a.out_dir, "sam2_zeroshot_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    with open(os.path.join(a.out_dir, "per_image.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "name", "n_boxes", "gt_area_pct", "dice_pct", "iou_pct"])
        for r in all_rows:
            w.writerow([r["dataset"], r["name"], r["n_boxes"], r["gt_area_pct"],
                        round(r["dice"] * 100, 2), round(r["iou"] * 100, 2)])
    for name, worst in fails.items():
        tiles = [make_failure_tile(img, gt, pred, boxes, f"{name} | {n} | Dice {d*100:.1f} | {len(boxes)} box")
                 for d, n, img, gt, pred, boxes in worst]
        sheet = Image.new("RGB", (tiles[0].width, sum(t.height for t in tiles)), (255, 255, 255))
        y = 0
        for t in tiles:
            sheet.paste(t, (0, y))
            y += t.height
        sheet.save(os.path.join(a.out_dir, f"failures_{name}.png"))
    print(f"\nĐã lưu kết quả tại: {a.out_dir}")


if __name__ == "__main__":
    main()

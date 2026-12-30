"""Bước 3 — Giai đoạn 1: huấn luyện Adapter trên DINOv2 đóng băng, chỉ dùng Loss 1 (Dice + BCE).

Chưa dùng SAM 2. Chọn checkpoint và ngưỡng chỉ bằng tập val; KHÔNG đụng tập test.

Chạy từ thư mục gốc repo (ví dụ):
  python -m src.train.train_stage1 --image_dir TrainDataset/TrainDataset/image --mask_dir TrainDataset/TrainDataset/masks
Kiểm thử pipeline (học thuộc 16 ảnh, không tăng cường; Dice nên > 0,9):
  python -m src.train.train_stage1 ... --overfit 16 --epochs 100 --batch_size 4 --run_name overfit_test
Mọi tham số mặc định lấy từ configs/stage1.yaml; cờ dòng lệnh ghi đè file cấu hình.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.data.stage1_dataset import Stage1Dataset  # noqa: E402
from src.models.adapter import DinoAdapter  # noqa: E402
from src.train.losses import dice_iou_per_image, loss1  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

THRS = [round(0.30 + 0.05 * i, 2) for i in range(9)]  # lưới ngưỡng 0,30 đến 0,70


def cfg_get(cfg, key, default=None):
    cur = cfg
    for k in key.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return default if cur is None else cur


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip() or None
    except Exception:
        return None


def sha256(path):
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage1.yaml")
    ap.add_argument("--image_dir")
    ap.add_argument("--mask_dir")
    ap.add_argument("--train_list")
    ap.add_argument("--val_list")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch_size", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--weight_decay", type=float)
    ap.add_argument("--warmup_epochs", type=float)
    ap.add_argument("--patience", type=int)
    ap.add_argument("--num_workers", type=int)
    ap.add_argument("--head_type", choices=["adapter", "linear"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--run_name")
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--resume", default="auto", help="auto | none | đường dẫn .pt")
    ap.add_argument("--overfit", type=int, default=0, help="kiểm thử: học thuộc N ảnh đầu, không tăng cường")
    return ap.parse_args()


@torch.no_grad()
def evaluate(model, loader, device, amp, thrs):
    model.eval()
    probs, gts, names, loss_sum = [], [], [], 0.0
    for x, y, n in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
            logits = model(x)
        loss_sum += loss1(logits, y).item() * len(n)
        probs.append(torch.sigmoid(logits.float()).squeeze(1).half().cpu())
        gts.append(y.squeeze(1).bool().cpu())
        names += list(n)
    P, G = torch.cat(probs).float(), torch.cat(gts)
    per_thr = {}
    for t in thrs:
        pred = P >= t
        d, i = dice_iou_per_image(pred, G)
        per_thr[t] = {"dice": d.mean().item(), "iou": i.mean().item(),
                      "empty_rate": (pred.flatten(1).sum(1) == 0).float().mean().item(),
                      "miss_rate_iou_lt_0.1": (i < 0.1).float().mean().item()}
    best_t = max(per_thr, key=lambda t: per_thr[t]["dice"])
    return {"loss": loss_sum / len(G), "per_thr": per_thr, "best_thr": best_t,
            "P": P, "G": G, "names": names}


def by_size(ev, thr):
    """Dice theo cỡ polyp (tertile diện tích mask trong chính tập đang đánh giá)."""
    G, P = ev["G"], ev["P"]
    area = G.flatten(1).float().mean(1)
    q1, q2 = torch.quantile(area, torch.tensor([1 / 3, 2 / 3]))
    d, _ = dice_iou_per_image(P >= thr, G)
    out = {}
    for name, m in (("small", area <= q1), ("medium", (area > q1) & (area <= q2)), ("large", area > q2)):
        out[name] = {"n": int(m.sum()), "dice": round(d[m].mean().item(), 4) if m.any() else None}
    return out


def save_vis(path, ev, image_dir, thr, k_small=2, k_med=2, k_large=1, k_worst=3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    P, G, names = ev["P"], ev["G"], ev["names"]
    area = G.flatten(1).float().mean(1)
    order = area.argsort().tolist()
    dice, _ = dice_iou_per_image(P >= thr, G)
    mid = len(order) // 2
    idx = order[:k_small] + order[mid - k_med // 2: mid - k_med // 2 + k_med] + order[-k_large:] \
        + dice.argsort().tolist()[:k_worst]
    idx = list(dict.fromkeys(idx))
    fig, axes = plt.subplots(len(idx), 4, figsize=(10, 2.6 * len(idx)))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(idx):
        img = np.asarray(Image.open(os.path.join(image_dir, names[i])).convert("RGB").resize((256, 256)))
        axes[r, 0].imshow(img)
        axes[r, 1].imshow(G[i].numpy(), cmap="gray")
        axes[r, 2].imshow(img)
        axes[r, 2].imshow(P[i].numpy(), cmap="jet", alpha=0.45, vmin=0, vmax=1)
        axes[r, 3].imshow((P[i] >= thr).numpy(), cmap="gray")
        if r == 0:
            for c, t in enumerate(["Ảnh gốc", "GT", "Heatmap", f"Ngưỡng {thr}"]):
                axes[r, c].set_title(t, fontsize=8)
        axes[r, 0].set_ylabel(f"{names[i][:10]}\nDice {dice[i]:.2f}", fontsize=7)
        for c in range(4):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_ckpt(path, model, opt, sched, scaler, epoch, best, bad, extra):
    ck = {"head": model.head.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
          "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "bad": bad, "extra": extra,
          "rng": {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state(),
                  "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}
    torch.save(ck, path + ".tmp")
    os.replace(path + ".tmp", path)


def main():
    a = parse_args()
    cfg = {}
    if a.config and os.path.exists(a.config):
        import yaml
        cfg = yaml.safe_load(open(a.config, encoding="utf-8")) or {}

    seed = a.seed if a.seed is not None else cfg_get(cfg, "seed", 42)
    image_dir = a.image_dir or cfg_get(cfg, "data.train_image_dir")
    mask_dir = a.mask_dir or cfg_get(cfg, "data.train_mask_dir")
    if not image_dir or not mask_dir:
        sys.exit("Thiếu --image_dir / --mask_dir (hoặc data.train_image_dir / train_mask_dir trong config)")
    train_list = a.train_list or cfg_get(cfg, "data.train_list", "splits/train_list.txt")
    val_list = a.val_list or cfg_get(cfg, "data.val_list", "splits/val_list.txt")
    epochs = a.epochs or cfg_get(cfg, "train.epochs", 30)
    bs = a.batch_size or cfg_get(cfg, "train.batch_size", 8)
    lr = a.lr or cfg_get(cfg, "train.lr", 1e-4)
    wd = a.weight_decay if a.weight_decay is not None else cfg_get(cfg, "train.weight_decay", 1e-2)
    warm = a.warmup_epochs if a.warmup_epochs is not None else cfg_get(cfg, "train.warmup_epochs", 1)
    patience = a.patience or cfg_get(cfg, "train.patience", 8)
    nw = a.num_workers if a.num_workers is not None else cfg_get(cfg, "train.num_workers", 2)
    head_type = a.head_type or cfg_get(cfg, "model.head_type", "adapter")
    backbone = cfg_get(cfg, "model.dinov2_checkpoint", "dinov2_vitb14")
    logit_size = cfg_get(cfg, "model.adapter.logit_size", 256)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda" and not a.no_amp and bool(cfg_get(cfg, "train.fp16", True))
    run = a.run_name or f"{head_type}_seed{seed}"
    ckpt_dir = os.path.join(cfg_get(cfg, "output.checkpoint_dir", "outputs/checkpoints/stage1"), run)
    log_dir = os.path.join(cfg_get(cfg, "output.log_dir", "outputs/logs/stage1"), run)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    set_seed(seed)
    print(f"run={run} | thiết bị={device} | amp={amp} | head={head_type} | epochs={epochs} | bs={bs} | lr={lr}")

    overfit = a.overfit
    train_ds = Stage1Dataset(image_dir, mask_dir, train_list, train=not overfit, seed=seed, limit=overfit)
    val_ds = Stage1Dataset(image_dir, mask_dir, train_list if overfit else val_list, train=False,
                           seed=seed, limit=overfit)
    pin = device == "cuda"
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin)
    print(f"train: {len(train_ds)} ảnh | val: {len(val_ds)} ảnh" + (" (CHẾ ĐỘ OVERFIT)" if overfit else ""))

    model = DinoAdapter(head_type=head_type, logit_size=logit_size, backbone_name=backbone).to(device)
    assert not any(p.requires_grad for p in model.backbone.parameters()), "DINOv2 phải đóng băng"
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"tham số huấn luyện: {sum(p.numel() for p in params):,} | đóng băng: "
          f"{sum(p.numel() for p in model.backbone.parameters()):,}")
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    ipe = math.ceil(len(train_ds) / bs)
    total, warm_it = epochs * ipe, max(1, int(warm * ipe))

    def lr_lambda(it):
        if it < warm_it:
            return (it + 1) / warm_it
        t = (it - warm_it) / max(1, total - warm_it)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    try:
        scaler = torch.amp.GradScaler(device, enabled=amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=amp)

    last_path, best_path = os.path.join(ckpt_dir, "last.pt"), os.path.join(ckpt_dir, "best.pt")
    start, best, bad = 0, -1.0, 0
    resume_path = last_path if a.resume == "auto" else (None if a.resume == "none" else a.resume)
    if resume_path and os.path.exists(resume_path):
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        model.head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start, best, bad = ck["epoch"] + 1, ck["best"], ck["bad"]
        try:
            random.setstate(ck["rng"]["py"])
            np.random.set_state(ck["rng"]["np"])
            torch.set_rng_state(ck["rng"]["torch"].cpu())
            if ck["rng"]["cuda"] is not None and device == "cuda":
                torch.cuda.set_rng_state_all([s.cpu() for s in ck["rng"]["cuda"]])
        except Exception as e:  # noqa: BLE001
            print("Không khôi phục được trạng thái RNG:", e)
        print(f"Tiếp tục từ epoch {start} (best Dice {best:.4f}) — {resume_path}")

    log_path = os.path.join(log_dir, "log.csv")
    cols = ["epoch", "lr", "train_loss", "val_loss", "val_dice_thr0.5", "val_best_thr", "val_dice_best_thr",
            "val_empty_rate_thr0.5", "val_miss_rate_thr0.5", "nan_batches", "seconds"]
    if not os.path.exists(log_path) or start == 0:
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(cols)

    for epoch in range(start, epochs):
        t0 = time.time()
        model.train()
        train_ds.set_epoch(epoch)
        g = torch.Generator()
        g.manual_seed(seed * 1000 + epoch)
        loader = DataLoader(train_ds, batch_size=bs, shuffle=True, generator=g, num_workers=nw, pin_memory=pin)
        tot, n, nan = 0.0, 0, 0
        for x, y, _ in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = loss1(logits, y)
            if not torch.isfinite(loss):
                nan += 1
                if nan > 10:
                    sys.exit("Quá nhiều batch NaN/Inf. Dừng lại để kiểm tra (thử --no_amp hoặc giảm lr).")
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(x)
            n += len(x)
        ev = evaluate(model, val_loader, device, amp, THRS)
        m5, bt = ev["per_thr"][0.5 if 0.5 in ev["per_thr"] else THRS[4]], ev["best_thr"]
        score = ev["per_thr"][bt]["dice"]
        improved = score > best + 1e-4
        if improved:
            best, bad = score, 0
            torch.save({"head": model.head.state_dict(), "epoch": epoch, "val_dice": score, "thr": bt,
                        "head_type": head_type, "backbone": backbone}, best_path)
        else:
            bad += 1
        save_ckpt(last_path, model, opt, sched, scaler, epoch, best, bad, {"run": run})
        secs = time.time() - t0
        row = [epoch, f"{sched.get_last_lr()[0]:.2e}", f"{tot / max(n, 1):.4f}", f"{ev['loss']:.4f}",
               f"{m5['dice']:.4f}", bt, f"{score:.4f}", f"{m5['empty_rate']:.4f}",
               f"{m5['miss_rate_iou_lt_0.1']:.4f}", nan, f"{secs:.0f}"]
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)
        print(f"[{epoch + 1}/{epochs}] train {row[2]} | val loss {row[3]} | Dice@0.5 {row[4]} | "
              f"best-thr {bt}: {row[6]} | rỗng {row[7]} | trượt {row[8]} | {secs:.0f}s{' *' if improved else ''}")
        if not overfit and bad >= patience:
            print(f"Dừng sớm: {patience} epoch liên tiếp không cải thiện.")
            break

    # ---- Đánh giá cuối bằng checkpoint tốt nhất (chỉ trên val) ----
    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.head.load_state_dict(ck["head"])
    ev = evaluate(model, val_loader, device, amp, THRS)
    bt = ev["best_thr"]
    metrics = {"best_epoch": ck["epoch"], "best_threshold": bt, "best_dice": ev["per_thr"][bt]["dice"],
               "per_threshold": {str(t): {k: round(v, 4) for k, v in d.items()} for t, d in ev["per_thr"].items()},
               "by_size_at_best_thr": by_size(ev, bt), "n_val": len(ev["names"]), "val_loss": ev["loss"]}
    with open(os.path.join(log_dir, "val_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    d, i = dice_iou_per_image(ev["P"] >= bt, ev["G"])
    area = ev["G"].flatten(1).float().mean(1) * 100
    with open(os.path.join(log_dir, "val_per_image.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["name", "gt_area_pct", f"dice_thr{bt}", f"iou_thr{bt}"])
        for k, nm in enumerate(ev["names"]):
            w.writerow([nm, round(area[k].item(), 3), round(d[k].item(), 4), round(i[k].item(), 4)])
    save_vis(os.path.join(log_dir, "val_vis.png"), ev, image_dir, bt)

    files = [train_list, val_list, "splits/cvc_sequences.csv", "src/models/adapter.py",
             "src/train/train_stage1.py", "src/train/losses.py", "src/data/augment.py", "configs/stage1.yaml"]
    info = {"run": run, "args": vars(a), "seed": seed, "epochs_planned": epochs, "batch_size": bs, "lr": lr,
            "head_type": head_type, "backbone": backbone, "amp": amp, "overfit": overfit,
            "git_commit": sh(["git", "rev-parse", "HEAD"]), "git_dirty": bool(sh(["git", "status", "--porcelain"])),
            "gpu": sh(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]),
            "torch": torch.__version__, "python": sys.version.split()[0],
            "file_sha256": {p: sha256(p) for p in files}, "best_checkpoint_sha256": sha256(best_path)}
    with open(os.path.join(log_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    print("\n=== KẾT QUẢ (tập val) ===")
    print(f"epoch tốt nhất: {ck['epoch'] + 1} | ngưỡng tốt nhất: {bt} | mDice heatmap: {metrics['best_dice']:.4f}")
    r = ev["per_thr"][bt]
    print(f"tỉ lệ ảnh heatmap rỗng: {r['empty_rate']:.4f} | tỉ lệ ảnh trượt (IoU<0.1): {r['miss_rate_iou_lt_0.1']:.4f}")
    print("theo cỡ polyp:", metrics["by_size_at_best_thr"])
    print("đã lưu:", log_dir, "|", best_path)


if __name__ == "__main__":
    main()

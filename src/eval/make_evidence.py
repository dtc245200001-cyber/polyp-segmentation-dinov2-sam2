"""Đóng gói bằng chứng của một lần chạy đánh giá (để sau này đưa vào báo cáo).

Đọc <run_dir>/sam2_zeroshot_results.json và per_image.csv, rồi ghi vào cùng thư mục:
  results_table.md   bảng kết quả (có cột tách 1 box / 2+ box)
  results_chart.png  biểu đồ mDice và mIoU
  run_info.json      lệnh đã chạy, ngày giờ, mã commit, GPU, phiên bản thư viện, mã băm SHA-256 của
                     checkpoint, file split, file code. Đây là dữ liệu để tái lập kết quả.
  evidence.zip       gói tất cả file trong thư mục (không đệ quy vào zip cũ)
Chỉ đọc kết quả có sẵn; không chạy lại mô hình.
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import zipfile
from datetime import datetime, timezone

TEST_SETS = ["Kvasir", "CVC-ClinicDB", "CVC-300", "CVC-ColonDB", "ETIS-LaribPolypDB"]


def sha256(path):
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip() or None
    except Exception:
        return None


def pkg_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


def fmt(v):
    return "-" if v is None else f"{v:.2f}"


def build_table(res):
    lines = ["| Tập | Số ảnh | mDice (%) | mIoU (%) | 1 box: n / mDice | 2+ box: n / mDice | Bỏ qua (không box) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for k, v in res.items():
        if k.startswith("_"):
            continue
        b = v.get("by_boxes", {})
        b1, b2 = b.get("1_box", {}), b.get("2plus_box", {})
        lines.append(f"| {k} | {v['n_images']} | {fmt(v['mDice'])} | {fmt(v['mIoU'])} | "
                     f"{b1.get('n_images', '-')} / {fmt(b1.get('mDice'))} | "
                     f"{b2.get('n_images', '-')} / {fmt(b2.get('mDice'))} | {v.get('n_skipped_no_box', '-')} |")
    m = res.get("_mean_5_test")
    if m:
        a, w = m["mean_of_sets"], m["weighted_by_images"]
        lines += ["", f"Trung bình 5 tập test, theo từng tập: mDice {a['mDice']:.2f}, mIoU {a['mIoU']:.2f}.",
                  f"Trung bình 5 tập test, theo số ảnh ({w['n_images']} ảnh): mDice {w['mDice']:.2f}, mIoU {w['mIoU']:.2f}."]
    return "\n".join(lines) + "\n"


def draw_chart(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    keys = [k for k in res if not k.startswith("_")]
    d, i = [res[k]["mDice"] for k in keys], [res[k]["mIoU"] for k in keys]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - 0.2, d, 0.4, label="mDice (%)", color="#2563eb")
    b2 = ax.bar(x + 0.2, i, 0.4, label="mIoU (%)", color="#10b981")
    ax.bar_label(b1, fmt="%.2f", fontsize=8)
    ax.bar_label(b2, fmt="%.2f", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(keys, rotation=15, ha="right")
    ax.set_ylim(0, 110)
    ax.set_ylabel("Điểm số (%)")
    ax.set_title("Bước 2: SAM 2 zero-shot + GT box (mốc cận trên)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--repo_dir", default=".")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--cmd", default=None, help="nguyên văn lệnh đã chạy")
    ap.add_argument("--hash_files", nargs="*", default=[], help="file cần ghi mã băm (split, code...)")
    a = ap.parse_args()

    rj = os.path.join(a.run_dir, "sam2_zeroshot_results.json")
    res = json.load(open(rj, encoding="utf-8"))

    with open(os.path.join(a.run_dir, "results_table.md"), "w", encoding="utf-8") as f:
        f.write(build_table(res))
    draw_chart(res, os.path.join(a.run_dir, "results_chart.png"))

    gpu = run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    info = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": a.cmd,
        "git_commit": run(["git", "-C", a.repo_dir, "rev-parse", "HEAD"]),
        "git_dirty": bool(run(["git", "-C", a.repo_dir, "status", "--porcelain"])),
        "gpu": gpu,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {p: pkg_version(p) for p in ["torch", "torchvision", "numpy", "scipy", "pillow", "SAM-2", "sam2"]},
        "checkpoint": {"path": a.ckpt, "sha256": sha256(a.ckpt)},
        "file_sha256": {p: sha256(p) for p in a.hash_files},
    }
    with open(os.path.join(a.run_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    zp = os.path.join(a.run_dir, "evidence.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for fn in sorted(os.listdir(a.run_dir)):
            p = os.path.join(a.run_dir, fn)
            if os.path.isfile(p) and fn != "evidence.zip":
                z.write(p, fn)
    print(open(os.path.join(a.run_dir, "results_table.md"), encoding="utf-8").read())
    print("Đã tạo:", zp)
    print("git_commit:", info["git_commit"], "| git_dirty:", info["git_dirty"])


if __name__ == "__main__":
    main()

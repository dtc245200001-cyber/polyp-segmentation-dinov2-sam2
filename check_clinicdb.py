r"""Xác thực mã chuỗi ClinicDB với ảnh PraNet. Chỉ đọc, không sửa file.
Chạy ví dụ (PowerShell, một dòng):
python check_clinicdb.py --train_img "D:\data\TrainDataset\TrainDataset\image" --seq_csv splits\cvc_sequences.csv --test_img "D:\data\TestDataset\CVC-ClinicDB\images"
--test_img là tùy chọn (thư mục ảnh test ClinicDB; có thể tên images hoặc image)."""
import argparse, csv, os
from collections import Counter
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--train_img", required=True)
ap.add_argument("--seq_csv", required=True)
ap.add_argument("--test_img", default=None)
a = ap.parse_args()

seq = {int(r["image_file"].rsplit(".", 1)[0]): r["sequence_id"] for r in csv.DictReader(open(a.seq_csv))}
stem = lambda f: f.rsplit(".", 1)[0]
train = sorted(int(stem(f)) for f in os.listdir(a.train_img) if stem(f).isdigit())
print(f"[1] ảnh ClinicDB trong train: {len(train)} | có mã chuỗi: {sum(i in seq for i in train)}")
cnt = Counter(seq[i] for i in train if i in seq)
print(f"    số chuỗi có mặt trong train: {len(cnt)}")
print("    kích thước từng chuỗi (id:số ảnh):", " ".join(f"{k}:{v}" for k, v in sorted(cnt.items(), key=lambda x: int(x[0]))))

def thumb(i):
    p = next(os.path.join(a.train_img, f) for f in (f"{i}.png", f"{i}.jpg", f"{i}.tif") if os.path.exists(os.path.join(a.train_img, f)))
    v = np.array(Image.open(p).convert("L").resize((32, 32)), float).ravel()
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-8)

T = np.stack([thumb(i) for i in train])
S = T @ T.T
np.fill_diagonal(S, -9)
nn = S.argmax(1)
same = np.mean([seq[train[j]] == seq[train[i]] for i, j in enumerate(nn)])
print(f"[2] tỉ lệ ảnh có ảnh giống nhất cùng chuỗi: {same:.3f}  (lần đo trước của tôi: ~0.911)")

missing = sorted(set(range(1, 613)) - set(train))
tr_seqs = set(cnt)
print(f"[3] số thứ tự 1–612 không có trong train: {len(missing)} (kỳ vọng 62)")
if a.test_img:
    tst = sorted(int(stem(f)) for f in os.listdir(a.test_img) if stem(f).isdigit())
    print(f"    ảnh trong thư mục test: {len(tst)} | số trùng với danh sách còn thiếu: {len(set(tst) & set(missing))}")
    print(f"    ảnh test thuộc chuỗi có trong train: {sum(seq.get(i) in tr_seqs for i in tst)}/{len(tst)}")
else:
    print(f"    (không có --test_img) thuộc chuỗi có trong train: {sum(seq[i] in tr_seqs for i in missing)}/{len(missing)}")

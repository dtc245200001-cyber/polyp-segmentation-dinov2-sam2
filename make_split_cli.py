r"""Chia train/val từ TrainDataset (PraNet), ClinicDB chia theo sequence_id.
Chạy: python make_split_cli.py --train_root <thư mục có image/ và masks/> --seq_csv <cvc_sequences.csv> --out_dir <thư mục ghi train_list.txt, val_list.txt>"""
import argparse, csv, os, random
from collections import defaultdict
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--train_root", required=True, help="thư mục chứa image/ và masks/")
ap.add_argument("--seq_csv", required=True)
ap.add_argument("--out_dir", required=True)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
SEED, FRAC = a.seed, 0.12
IMG, MSK = os.path.join(a.train_root, "image"), os.path.join(a.train_root, "masks")
os.makedirs(a.out_dir, exist_ok=True)
rng = random.Random(SEED)
seq = {int(r["image_file"][:-4]): r["sequence_id"] for r in csv.DictReader(open(a.seq_csv))}
names = sorted(os.listdir(IMG))
area = {n: float((np.array(Image.open(f"{MSK}/{n}").convert("L")) > 127).mean()) for n in names}
cvc = [n for n in names if n[:-4].isdigit()]
kva = [n for n in names if not n[:-4].isdigit()]
q1, q2 = np.quantile(list(area.values()), [1/3, 2/3])
size = lambda n: int(area[n] > q1) + int(area[n] > q2)

def thumb(n):
    a = np.array(Image.open(f"{IMG}/{n}").convert("L").resize((32, 32)), float).ravel()
    a -= a.mean()
    return a / (np.linalg.norm(a) + 1e-8)

# Kvasir: gộp ảnh gần trùng thành nhóm, rồi phân tầng theo kích thước polyp
T = np.stack([thumb(n) for n in kva])
S = T @ T.T
parent = list(range(len(kva)))
def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]; i = parent[i]
    return i
for i, j in zip(*np.where(np.triu(S, 1) > 0.95)):
    parent[find(i)] = find(j)
groups = defaultdict(list)
for i, n in enumerate(kva):
    groups[find(i)].append(n)
val = []
for b in range(3):
    gs = [g for g in groups.values() if size(g[0]) == b]
    rng.shuffle(gs)
    target, got = round(FRAC * sum(map(len, gs))), 0
    for g in gs:
        if got + len(g) <= target:
            val += g; got += len(g)

# ClinicDB: lấy trọn chuỗi; chọn tổ hợp khớp số ảnh và phân bố kích thước nhất
by = defaultdict(list)
for n in cvc:
    by[seq[int(n[:-4])]].append(n)
want = np.array([sum(size(n) == b for n in cvc) for b in range(3)]) * FRAC
best = None
for _ in range(20000):
    ids = sorted(by); rng.shuffle(ids)
    pick, c = [], 0
    for s in ids:
        if c >= FRAC * len(cvc) - 3: break
        pick.append(s); c += len(by[s])
    have = np.array([sum(size(n) == b for s in pick for n in by[s]) for b in range(3)])
    cost = np.abs(have - want).sum()
    if best is None or cost < best[0]:
        best = (cost, pick)
val += [n for s in best[1] for n in by[s]]
train = [n for n in names if n not in set(val)]
for f, l in [("train_list.txt", train), ("val_list.txt", sorted(val))]:
    open(os.path.join(a.out_dir, f), "w").write("\n".join(l) + "\n")

# Kiểm tra
assert not set(train) & set(val) and len(train) + len(val) == len(names)
assert not {seq[int(n[:-4])] for n in train if n in cvc} & set(best[1])
print("train", len(train), "val", len(val))
print("val Kvasir", sum(n in kva for n in val), "ClinicDB", sum(n in cvc for n in val), "chuỗi", best[1])
for nm, l in [("train", train), ("val", val)]:
    print(nm, "size nhỏ/vừa/lớn", [sum(size(n) == b for n in l) for b in range(3)])
print("nhóm Kvasir gần trùng:", sum(len(g) > 1 for g in groups.values()))
tc = {int(n[:-4]) for n in cvc}
test = set(range(1, 613)) - tc
print("ảnh ClinicDB ngoài train:", len(test), "| thuộc chuỗi có trong train:", sum(seq[i] in {seq[j] for j in tc} for i in test))
C = np.stack([thumb(n) for n in cvc]); C = C @ C.T
s = np.array([seq[int(n[:-4])] for n in cvc])
np.fill_diagonal(C, -9)
print("láng giềng giống nhất cùng chuỗi:", (s[C.argmax(1)] == s).mean())

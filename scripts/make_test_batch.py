"""Make a small test batch (image_id,label) from your own train.txt, to test the
Jenkins loop before the grader pushes data/batch_01.csv.

    python scripts/make_test_batch.py kaggle_out/splits/train.txt data/batch_00.csv 1000 [seed]
"""
import csv
import random
import sys

src, dst = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 300
seed = int(sys.argv[4]) if len(sys.argv) > 4 else n
ids = [l.strip() for l in open(src) if l.strip()]
rows = random.Random(seed).sample(ids, n)
with open(dst, "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["image_id", "label"])
    for iid in rows:
        w.writerow([iid, iid.split("/")[0]])
print(f"wrote {dst}: {n} rows")

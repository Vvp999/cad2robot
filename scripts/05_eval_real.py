"""05_eval_real.py - test a trained model on a folder of real photos.

1. Finds near-duplicate photos (e.g. double clicks, "(2)" copies), so the numbers stay honest.
2. Runs the detector on every photo and prints boxes + confidences.
3. Prints a summary (photos with 0, 1, 2+ boxes), counting each duplicate group only once.

Run in the training venv, e.g.:
    python scripts\\05_eval_real.py runs\\v5\\weights\\best.pt data\\real_test_vblock
Optional third argument: confidence threshold (default 0.25).
"""
import glob
import os
import sys

import numpy as np
from PIL import Image
from ultralytics import YOLO

MODEL = sys.argv[1] if len(sys.argv) > 1 else r"runs\v5\weights\best.pt"
FOLDER = sys.argv[2] if len(sys.argv) > 2 else r"data\real_test_vblock"
CONF = float(sys.argv[3]) if len(sys.argv) > 3 else 0.25
DUP_LIMIT = 4.0          # average pixel difference (0-255) below which two photos count as duplicates

paths = sorted(p for p in glob.glob(os.path.join(FOLDER, "*.*"))
               if p.lower().endswith((".jpg", ".jpeg", ".png")))
print(f"{len(paths)} photos in {FOLDER}\n")

# ---- 1. Near-duplicates: shrink every photo to 64x36 grey and compare ----
small = [np.asarray(Image.open(p).convert("L").resize((64, 36)), dtype=float) for p in paths]
group = list(range(len(paths)))               # each photo starts in its own group
for i in range(len(paths)):
    for j in range(i):
        if group[j] == j and np.abs(small[i] - small[j]).mean() < DUP_LIMIT:
            group[i] = j                      # photo i is a copy of photo j
            break
dups = [(os.path.basename(paths[i]), os.path.basename(paths[group[i]]))
        for i in range(len(paths)) if group[i] != i]
print("Near-duplicates (counted once):" if dups else "No near-duplicates found.")
for a, b in dups:
    print(f"  {a}  = copy of  {b}")

# ---- 2. Detection ----
model = YOLO(MODEL)
print(f"\nModel {MODEL}, conf {CONF}")
counts = {}
for i, r in enumerate(model.predict(paths, conf=CONF, verbose=False, stream=True)):
    confs = [round(float(c), 2) for c in r.boxes.conf]
    mark = "" if group[i] == i else "   (duplicate, not counted)"
    print(f"  {os.path.basename(paths[i])}: {len(confs)} box(es) {confs}{mark}")
    if group[i] == i:
        counts[len(confs)] = counts.get(len(confs), 0) + 1

# ---- 3. Summary over unique photos ----
unique = sum(counts.values())
print(f"\nUnique photos: {unique}")
for n in sorted(counts):
    print(f"  {n} box(es): {counts[n]} photos")

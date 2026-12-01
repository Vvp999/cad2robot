"""06_move_duplicates.py - move near-duplicate photos into a _duplicates subfolder.

Same check as 05_eval_real.py: every photo is shrunk to 64x36 grey; if it differs from an
earlier photo by less than DUP_LIMIT on average, it is a copy. Copies are MOVED (not deleted)
to <folder>\\_duplicates, so you can check them and bring any back.

    python scripts\\06_move_duplicates.py data\\real_test_vblock
"""
import glob
import os
import shutil
import sys

import numpy as np
from PIL import Image

FOLDER = sys.argv[1] if len(sys.argv) > 1 else r"data\real_test_vblock"
DUP_LIMIT = 4.0

paths = sorted(p for p in glob.glob(os.path.join(FOLDER, "*.*"))
               if p.lower().endswith((".jpg", ".jpeg", ".png")))
small = [np.asarray(Image.open(p).convert("L").resize((64, 36)), dtype=float) for p in paths]

keep = []                                     # indices of photos we keep
dup_dir = os.path.join(FOLDER, "_duplicates")
moved = 0
for i, p in enumerate(paths):
    original = next((j for j in keep if np.abs(small[i] - small[j]).mean() < DUP_LIMIT), None)
    if original is None:
        keep.append(i)
        continue
    os.makedirs(dup_dir, exist_ok=True)
    shutil.move(p, os.path.join(dup_dir, os.path.basename(p)))
    print(f"moved {os.path.basename(p)}  (copy of {os.path.basename(paths[original])})")
    moved += 1

print(f"\nKept {len(keep)} photos, moved {moved} duplicates to {dup_dir}")

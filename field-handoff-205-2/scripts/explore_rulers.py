#!/usr/bin/env python3
"""Explore ruler pixel geometry in the NS-01 before-transmitted sheet."""
import sys
import numpy as np
from PIL import Image

PNG = "/workspace/field-handoff-205-2/evidence/ns01-frame0-Before__transmitted.png"
img = np.asarray(Image.open(PNG).convert("RGB"))
print("shape", img.shape)

def px(x, y):
    return tuple(int(v) for v in img[y, x])

# Known drawing anchors from demo._ruler (generator truth, used only to seed search)
for name, (x, y) in {
    "v-baseline-mid": (50, 250), "v-tick-major-y84-x40": (40, 84),
    "v-tick-minor-y96-x47": (47, 96), "v-zero-tick-end-x37": (37, 84),
    "h-bar-mid": (585, 466), "h-left-tick": (535, 465), "h-right-tick": (635, 465),
    "sky": (10, 300), "specimen": (200, 120),
}.items():
    print(f"{name:28s} ({x},{y}) -> {px(x,y)}")

# Ink mask candidate: light cyan ink on dark navy
R, G, B = img[..., 0].astype(int), img[..., 1].astype(int), img[..., 2].astype(int)
ink = (R > 140) & (G > 180) & (B > 200)
print("ink total", int(ink.sum()))

# Vertical ruler region projections
vroi = ink[40:450, 0:95]
col_counts = vroi.sum(axis=0)
top_cols = np.argsort(col_counts)[-12:][::-1]
print("V region top columns (x: count):", [(int(c), int(col_counts[c])) for c in sorted(top_cols)])
row_counts = vroi.sum(axis=1)
# tick rows have elevated counts around x 37..51
tick_zone = ink[40:450, 30:52]
trc = tick_zone.sum(axis=1)
rows = np.where(trc >= 5)[0] + 40
# cluster consecutive rows
clusters = []
for y in rows:
    if clusters and y - clusters[-1][-1] <= 2:
        clusters[-1].append(int(y))
    else:
        clusters.append([int(y)])
print("V tick clusters (y center, width-px count max):")
for cl in clusters:
    yc = sum(cl) / len(cl)
    y0, y1 = cl[0], cl[-1]
    # max ink extent leftwards at cluster center row
    yy = int(round(yc))
    xs = np.where(ink[yy, 20:60])[0] + 20
    extent = (int(xs.min()), int(xs.max())) if len(xs) else None
    print(f"  y={yc:7.2f} rows {y0}-{y1} h={len(cl)} inkx={extent} count@center={int(trc[yy-40])}")

# Horizontal bar region
hroi = ink[450:490, 500:680]
hcol = hroi.sum(axis=0)
hrow = hroi.sum(axis=1)
print("H region top rows (y: count):", [(int(r+450), int(hrow[r])) for r in np.argsort(hrow)[-8:][::-1]])
print("H region top cols (x: count):", [(int(c+500), int(hcol[c])) for c in np.argsort(hcol)[-12:][::-1]])
# bar row profile around y=466
for y in range(462, 472):
    xs = np.where(ink[y, 520:660])[0] + 520
    if len(xs):
        print(f"  H row y={y}: x {int(xs.min())}..{int(xs.max())} n={len(xs)}")
# end tick columns profile
for x in range(530, 542):
    ys = np.where(ink[455:478, x])[0] + 455
    if len(ys):
        print(f"  H left tick col x={x}: y {int(ys.min())}..{int(ys.max())} n={len(ys)}")
for x in range(630, 642):
    ys = np.where(ink[455:478, x])[0] + 455
    if len(ys):
        print(f"  H right tick col x={x}: y {int(ys.min())}..{int(ys.max())} n={len(ys)}")

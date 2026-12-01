#!/usr/bin/env python3
"""Explore support mask and feature geometry for route placement."""
import sys
import numpy as np
sys.path.insert(0, "/workspace")
from snowsection.demo import survey_frames

frames = survey_frames()
f = frames[0]
rgb, valid = f.rgb, f.valid
print("rgb", rgb.shape, "valid fraction", valid.mean())
ys, xs = np.where(valid)
print("valid bbox x", xs.min(), xs.max(), "y", ys.min(), ys.max())
# holes are valid==False inside specimen bbox
inside = np.zeros_like(valid); inside[80:424, 80:645] = True
holes = inside & ~valid
from scipy.ndimage import label
lab, n = label(holes)
print("hole components:", n)
for i in range(1, n+1):
    yy, xx = np.where(lab == i)
    print(f"  hole {i}: x {xx.min()}..{xx.max()} y {yy.min()}..{yy.max()} n={len(xx)}")

R, G, B = rgb[...,0].astype(int), rgb[...,1].astype(int), rgb[...,2].astype(int)
# dark ice-lens band: dark navy, notably B>R and low luminance
lum = 0.2126*R + 0.7152*G + 0.0722*B
dark_lens = valid & (lum < 110) & (B > R + 15)
lab2, n2 = label(dark_lens)
print("dark lens components:", n2)
comps = []
for i in range(1, n2+1):
    yy, xx = np.where(lab2 == i)
    if len(xx) > 200:
        comps.append((len(xx), xx.min(), xx.max(), yy.min(), yy.max()))
for c in sorted(comps, reverse=True)[:6]:
    print("  lens comp n,x0,x1,y0,y1 =", c)

# per-column dark band midline for the main lens
cols = range(85, 645, 25)
print("dark-band mid y per x (where found):")
for x in cols:
    yy = np.where(dark_lens[:, x])[0]
    if len(yy):
        print(f"  x={x:3d} y {yy.min():3d}..{yy.max():3d} mid={(yy.min()+yy.max())/2:.1f} n={len(yy)}")
    else:
        print(f"  x={x:3d} none")

# roof line (top specimen boundary ~ first valid row per col)
print("roof/top valid row per x:")
for x in range(90, 641, 60):
    yy = np.where(valid[:, x])[0]
    print(f"  x={x:3d} first valid y={yy.min() if len(yy) else None}")

# Candidate route support check
def seg_support(p, q, step=0.5):
    p = np.array(p, float); q = np.array(q, float)
    d = q - p; L = np.hypot(*d)
    n = int(L/step) + 1
    ts = np.linspace(0, 1, n)
    pts = p[None,:] + ts[:,None]*d[None,:]
    xi = np.rint(pts[:,0]).astype(int); yi = np.rint(pts[:,1]).astype(int)
    ok = (xi>=0)&(xi<720)&(yi>=0)&(yi<504)
    v = valid[yi[ok], xi[ok]]
    return L, v.mean() if len(v) else 0, len(v)

cands = {
 "Vroute A": ([(96,120),(250,300),(560,150)]),
 "Vroute B": ([(100,110),(210,240),(640,230)]),
 "Lroute":    ([(95,100),(95,390),(620,390)]),
 "Vroute C":  ([(110,105),(208,238),(600,400)]),
}
for name, pts in cands.items():
    print(name)
    for i in range(len(pts)-1):
        L, sup, n = seg_support(pts[i], pts[i+1])
        print(f"  seg{i+1} {pts[i]}->{pts[i+1]} px={L:.1f} mm@.24={L*.24:.2f} support={sup:.4f} samples={n}")
    tot = sum(seg_support(pts[i], pts[i+1])[0] for i in range(len(pts)-1))
    print(f"  TOTAL px={tot:.1f} mm@.24={tot*.24:.2f}")

#!/usr/bin/env python3
"""GSB-205-2 — joint two-ruler calibration and kinked-route length guarantee.

Single source of truth for the handoff package. Reads the exact NS-01
before-transmitted sheet that the SnowSection workbench stores, measures the
horizontal 24 mm bar and the vertical mm ruler from pixel ink, archives them
as ONE field-of-view calibration with a bounded inter-axis angle, and evaluates
a selected kinked ordinary measurement line under ONE shared calibration
realization (joint box propagation — never per-segment independent worst case).

Outputs (under ../records and ../annotated):
  ruler-evidence.json, calibration-v1.json, route-p205-v1.json,
  guarantee-p205-v1.json, stations-p205-v1.csv,
  01-calibration-evidence.png, 02-route-overview.png,
  03-corner-ambiguity.png, 04-guarantee-envelope.png

Coordinates follow the SnowSection convention: zero-based pixel centres in the
decoded detector plane, [x, y] with y down.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
EVIDENCE_PNG = ROOT / "evidence" / "ns01-frame0-Before__transmitted.png"
RECORDS = ROOT / "records"
ANNOT = ROOT / "annotated"
RECORDS.mkdir(parents=True, exist_ok=True)
ANNOT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- route spec
ROUTE_ID = "P-205"
ROUTE_NAME = "Snow-section patrol kinked line P-205 (selected original line)"
# [x, y] pixel centres; P1 is the single corner. Chosen on the NS-01 sheet so
# the two legs have opposite vertical senses (a V-shaped traverse that dips
# to the coarse band at the corner and rises to the upper layers), clear of
# the two detector-mask gaps.
ROUTE_POINTS = [[100.0, 118.0], [240.0, 305.0], [540.0, 175.0]]
CORNER = 1
LIMIT_MM = 140.0          # archived "given dimension" for this handoff
STATION_GRID_MM = 5.0     # field mileage grid
FINE_GRID_MM = 1.0        # fine chainage scan around the corner band

# --------------------------------------------- v1 calibration uncertainty box
# Bounded intervals, NOT statistical confidence intervals: the guarantee must
# hold for every calibration tuple inside the box.
ANGLE_NOM_DEG = 90.0
ANGLE_RANGE_DEG = (87.0, 93.0)      # probe-reinstall inter-axis range (v1)
MARK_ENDPOINT_HALF_BOUND_PX = 0.5   # per-mark re-point/localisation bound
V_LABEL_ROUND_HALF_MM = 0.5         # integer mm labels read to nearest mm

APP_SCALE_MM_PER_PX = 0.24          # capture metadata / exercise pitch

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT, size)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- ruler math
def pca_angle(points_xy: np.ndarray) -> tuple[float, float]:
    """Principal-axis direction angle in degrees (atan2 dy, dx) mod 180."""
    c = points_xy.mean(axis=0)
    cov = np.cov((points_xy - c).T)
    vals, vecs = np.linalg.eigh(cov)
    direction = vecs[:, int(np.argmax(vals))]
    ang = math.degrees(math.atan2(direction[1], direction[0])) % 180.0
    return ang, float(np.sqrt(max(vals.max(), 0.0)))


def _signed_line_angle(deg_mod180: float) -> float:
    """Line orientation normalized to (-90, 90] degrees from +x (y down)."""
    return round(((deg_mod180 + 90.0) % 180.0) - 90.0, 4)


def detect_rulers(rgb: np.ndarray) -> dict:
    R, G, B = (rgb[..., i].astype(int) for i in range(3))
    ink = (R > 140) & (G > 180) & (B > 200)

    # ---- vertical mm ruler: tick rows in x∈[30,52], y∈[70,435]
    zone = ink[70:436, 30:52]
    row_counts = zone.sum(axis=1)
    tick_rows = np.where(row_counts >= 5)[0] + 70
    clusters: list[list[int]] = []
    for y in tick_rows:
        y = int(y)
        if clusters and y - clusters[-1][-1] <= 2:
            clusters[-1].append(y)
        else:
            clusters.append([y])
    ticks = []
    for cl in clusters:
        yc = float(np.mean(cl))
        yi = int(round(yc))
        row_ink_x = np.where(ink[yi, 30:52])[0] + 30
        x_min = int(row_ink_x.min()) if len(row_ink_x) else None
        major = bool(x_min is not None and x_min <= 39)  # long ticks reach x=37
        ticks.append({"y_px": round(yc, 3), "major": major, "tick_ink_x_min": x_min,
                      "tick_ink_x_max": int(row_ink_x.max()) if len(row_ink_x) else None})
    ys = np.array([t["y_px"] for t in ticks])
    ks = np.arange(len(ticks), dtype=float)
    b, a = np.polyfit(ks, ys, 1)          # y = b*k + a
    lattice_resid = float(np.max(np.abs(ys - (b * ks + a))))
    major_ticks = [t for t in ticks if t["major"]]
    major_ys = np.array([t["y_px"] for t in major_ticks])
    # printed labels in drawing order (field readings of the numbered marks)
    printed_labels = [0, 12, 23, 35, 46, 58, 69, 81]
    label_slope, label_intercept = np.polyfit(major_ys, printed_labels, 1)  # mm = slope*y + icpt

    v_ink_pts = np.column_stack(np.where(ink[78:432, 47:53])[::-1])  # (x,y)
    v_angle, v_scatter = pca_angle(v_ink_pts.astype(float))
    v0 = [50.0, float(major_ticks[0]["y_px"])]
    v1 = [50.0, float(major_ticks[-1]["y_px"])]
    v_span = math.hypot(v1[0] - v0[0], v1[1] - v0[1])
    ev = MARK_ENDPOINT_HALF_BOUND_PX
    sv_lo = (printed_labels[-1] - V_LABEL_ROUND_HALF_MM) / (v_span + 2 * ev)
    sv_hi = (printed_labels[-1] + V_LABEL_ROUND_HALF_MM) / (v_span - 2 * ev)

    # ---- horizontal 24 mm bar: bar row y=466, end-tick columns x=535/635
    h_tick_cols = []
    for x_seed in (535, 635):
        col_counts = ink[455:479, x_seed - 1:x_seed + 2].sum(axis=0)
        xc = x_seed - 1 + int(np.argmax(col_counts))
        h_tick_cols.append(xc)
    h_ink_pts = np.column_stack(np.where(ink[455:476, 530:641])[::-1]).astype(float)
    h_angle, h_scatter = pca_angle(h_ink_pts)
    h0 = [float(h_tick_cols[0]), 466.0]
    h1 = [float(h_tick_cols[1]), 466.0]
    h_span = math.hypot(h1[0] - h0[0], h1[1] - h0[1])
    h_nominal_mm = 24.0
    sh_lo = h_nominal_mm / (h_span + 2 * ev)
    sh_hi = h_nominal_mm / (h_span - 2 * ev)

    return {
        "vertical_ruler": {
            "name": "Vertical measured mm ruler (left of sheet)",
            "axis_direction_positive": "+y (toward increasing printed labels)",
            "endpoints_px": [v0, v1],
            "span_px": round(v_span, 4),
            "detected_axis_angle_deg_mod180": round(v_angle, 5),
            "axis_orientation_signed_deg": _signed_line_angle(v_angle),
            "pca_point_scatter_px": round(v_scatter, 4),
            "tick_count": len(ticks),
            "tick_rows_px": [t["y_px"] for t in ticks],
            "major_tick_rows_px": [t["y_px"] for t in major_ticks],
            "major_tick_count": len(major_ticks),
            "tick_lattice_pitch_px_per_interval": round(float(b), 5),
            "tick_lattice_intercept_y_px": round(float(a), 4),
            "tick_lattice_max_residual_px": round(lattice_resid, 4),
            "printed_labels_mm_at_major_ticks": printed_labels,
            "label_regression_mm_per_px": round(float(label_slope), 6),
            "label_regression_intercept_mm": round(float(label_intercept), 4),
            "reading_last_label_mm": printed_labels[-1],
            "label_rounding_half_bound_mm": V_LABEL_ROUND_HALF_MM,
            "endpoint_half_bound_px": ev,
            "scale_nominal_from_label_span_mm_per_px": round(printed_labels[-1] / v_span, 6),
            "scale_interval_mm_per_px": [round(sv_lo, 6), round(sv_hi, 6)],
            "scale_nominal_exercise_pitch_mm_per_px": APP_SCALE_MM_PER_PX,
        },
        "horizontal_ruler": {
            "name": "Horizontal measured 24 mm bar (bottom-right)",
            "axis_direction_positive": "+x (left end tick to right end tick)",
            "endpoints_px": [h0, h1],
            "span_px": round(h_span, 4),
            "detected_axis_angle_deg_mod180": round(h_angle, 5),
            "axis_orientation_signed_deg": _signed_line_angle(h_angle),
            "pca_point_scatter_px": round(h_scatter, 4),
            "bar_row_y_px": 466,
            "certified_length_mm": h_nominal_mm,
            "endpoint_half_bound_px": ev,
            "scale_nominal_mm_per_px": round(h_nominal_mm / h_span, 6),
            "scale_interval_mm_per_px": [round(sh_lo, 6), round(sh_hi, 6)],
        },
        "included_angle": {
            "detected_from_axes_deg": round(_included_angle(h0, h1, v0, v1), 5),
            "nominal_archive_deg": ANGLE_NOM_DEG,
            "archived_range_deg": list(ANGLE_RANGE_DEG),
            "range_basis": ("Pixel-axis PCA/tick fits centre the axes at 90.0 deg with sub-pixel "
                           "scatter; after the probe was refitted the field can only certify the "
                           "inter-axis angle within this bounded range until the third (diagonal) "
                           "measured ruler arrives."),
        },
        "ink_mask_rule": "R,G,B thresholds on light-cyan ruler ink (R>140,G>180,B>200).",
    }


def _included_angle(h0, h1, v0, v1):
    h = np.array(h1) - np.array(h0)
    v = np.array(v1) - np.array(v0)
    cos = float(np.dot(h, v) / (np.linalg.norm(h) * np.linalg.norm(v)))
    return math.degrees(math.acos(max(-1, min(1, cos))))


# ------------------------------------------------------- joint calibration model
def seg_length_mm(dx: float, dy: float, sh: float, sv: float, theta_deg: float) -> float:
    """Oblique ruler-basis metric for one pixel segment.

    Pixel displacement (dx,dy) decomposes along the two ruler image directions
    which coincide with detector +x / +y on this sheet. qH=sh*dx and qV=sv*dy
    are the component lengths in the two ruler axes (mm); theta is the shared
    included angle of the physical calibration axes. The sign of qV carries
    the direction sense, so legs with opposite vertical signs respond to theta
    in opposite directions.
    """
    qh, qv = sh * dx, sv * dy
    c = math.cos(math.radians(theta_deg))
    return math.sqrt(max(0.0, qh * qh + qv * qv + 2.0 * qh * qv * c))


def route_lengths(points, sh, sv, theta):
    ds = np.diff(np.asarray(points, float), axis=0)
    lens = [seg_length_mm(float(dx), float(dy), sh, sv, theta) for dx, dy in ds]
    return lens


def envelope(points, sh_box, sv_box, th_box, grid=(61, 61, 121)):
    """Dense box scan + Nelder-Mead refinement of L and each segment length."""
    shs = np.linspace(*sh_box, grid[0])
    svs = np.linspace(*sv_box, grid[1])
    ths = np.linspace(*th_box, grid[2])
    pts = np.asarray(points, float)
    ds = np.diff(pts, axis=0)

    def total(sh, sv, th):
        return sum(seg_length_mm(float(dx), float(dy), sh, sv, th) for dx, dy in ds)

    # vectorised coarse scan for the total
    SH, SV, TH = np.meshgrid(shs, svs, ths, indexing="ij")
    L = np.zeros_like(SH)
    segL = [np.zeros_like(SH) for _ in ds]
    for i, (dx, dy) in enumerate(ds):
        qh = SH * dx
        qv = SV * dy
        C = np.cos(np.radians(TH))
        seg = np.sqrt(np.maximum(0, qh * qh + qv * qv + 2 * qh * qv * C))
        segL[i] = seg
        L += seg
    idx_hi = np.unravel_index(np.argmax(L), L.shape)
    idx_lo = np.unravel_index(np.argmin(L), L.shape)
    bounds = [sh_box, sv_box, th_box]

    def clip(x):
        return [float(min(max(v, b[0]), b[1])) for v, b in zip(x, bounds)]

    def total_clipped(x):
        xc = clip(x)
        return total(xc[0], xc[1], xc[2])

    def refine(start, maximize):
        best_x = clip(start)
        best_v = total(best_x[0], best_x[1], best_x[2])
        try:
            res = minimize(lambda x: -total_clipped(x) if maximize else total_clipped(x),
                           clip(start), method="Nelder-Mead",
                           options={"xatol": 1e-9, "fatol": 1e-9, "maxiter": 2000,
                                    "adaptive": True})
            cx = clip(res.x)
            cv = total(cx[0], cx[1], cx[2])
            if (maximize and cv > best_v) or (not maximize and cv < best_v):
                best_x, best_v = cx, cv
        except (OverflowError, ValueError, FloatingPointError):
            pass
        if maximize:
            gx = clip([float(SH[idx_hi]), float(SV[idx_hi]), float(TH[idx_hi])])
            gv = total(gx[0], gx[1], gx[2])
            if gv > best_v:
                best_x, best_v = gx, gv
        else:
            gx = clip([float(SH[idx_lo]), float(SV[idx_lo]), float(TH[idx_lo])])
            gv = total(gx[0], gx[1], gx[2])
            if gv < best_v:
                best_x, best_v = gx, gv
        return best_x, best_v

    hi_x, L_hi = refine([float(SH[idx_hi]), float(SV[idx_hi]), float(TH[idx_hi])], True)
    lo_x, L_lo = refine([float(SH[idx_lo]), float(SV[idx_lo]), float(TH[idx_lo])], False)
    # per-segment individual extrema (naive stacked worst case)
    seg_env = []
    for i in range(len(ds)):
        si_hi = float(segL[i].max())
        si_lo = float(segL[i].min())
        seg_env.append({"segment": i + 1, "length_lo_mm": round(si_lo, 5),
                        "length_hi_mm": round(si_hi, 5)})
    # joint corner chainage = length of segment 1 over the box
    mc_grid = segL[0]
    mc_lo, mc_hi = float(mc_grid.min()), float(mc_grid.max())
    return {
        "L_lo_mm": round(L_lo, 5), "L_hi_mm": round(L_hi, 5),
        "L_max_calibration": {"sh": round(hi_x[0], 6), "sv": round(hi_x[1], 6),
                              "theta_deg": round(hi_x[2], 4)},
        "L_min_calibration": {"sh": round(lo_x[0], 6), "sv": round(lo_x[1], 6),
                               "theta_deg": round(lo_x[2], 4)},
        "segments_joint_envelope": seg_env,
        "naive_stacked_upper_mm": round(sum(s["length_hi_mm"] for s in seg_env), 5),
        "corner_chainage_lo_mm": round(mc_lo, 5),
        "corner_chainage_hi_mm": round(mc_hi, 5),
        "grid_points": int(L.size),
    }


def sensitivity_table(points, sh_box, sv_box, half_widths=(0.5, 1.0, 2.0, 3.0, 5.0)):
    """Joint envelope and corner band for several archived angle ranges."""
    rows = []
    for delta in half_widths:
        g = envelope(points, sh_box, sv_box, (90.0 - delta, 90.0 + delta), grid=(41, 41, 61))
        rows.append({
            "angle_range_deg": [round(90 - delta, 2), round(90 + delta, 2)],
            "L_lo_mm": g["L_lo_mm"], "L_hi_mm": g["L_hi_mm"],
            "corner_chainage_band_mm": [g["corner_chainage_lo_mm"], g["corner_chainage_hi_mm"]],
            "pass_vs_140": bool(g["L_hi_mm"] <= 140.0),
        })
    return rows


def limit_cross_table(gua, limits=(128, 130, 132, 134, 136, 138, 140, 142, 145, 150)):
    out = []
    for Ls in limits:
        if gua["L_hi_mm"] <= Ls:
            verdict = "guaranteed_pass"
        elif gua["L_lo_mm"] > Ls:
            verdict = "definite_exceed"
        else:
            verdict = "indeterminate"
        out.append({"limit_mm": Ls, "verdict": verdict,
                    "margin_vs_Lmax_mm": round(Ls - gua["L_hi_mm"], 3)})
    return out


def nominal_lengths(points, sh, sv, theta):
    return route_lengths(points, sh, sv, theta)


# ------------------------------------------------------- station re-point map
def station_loci(points, m_values, calib_samples):
    """For each chainage m (mm), collect image loci over calibration samples.

    Returns per-station assignment counts and projected spread on each leg.
    """
    pts = np.asarray(points, float)
    seg_vec = np.diff(pts, axis=0)
    seg_px_len = np.linalg.norm(seg_vec, axis=1)
    seg_dir = seg_vec / seg_px_len[:, None]
    out = []
    for m in m_values:
        placements = []
        for sh, sv, th in calib_samples:
            lens = route_lengths(pts, sh, sv, th)
            cum = 0.0
            placed = False
            for i, li in enumerate(lens):
                if m <= cum + li + 1e-9 or i == len(lens) - 1:
                    t = min(max((m - cum) / li, 0.0), 1.0) if li > 0 else 0.0
                    q = pts[i] + t * seg_vec[i]
                    placements.append({"seg": i, "xy": (float(q[0]), float(q[1])),
                                       "frac": float(t), "seg_len_mm": li})
                    placed = True
                    break
                cum += li
            if not placed:
                placements.append({"seg": -1, "xy": (None, None), "frac": None, "seg_len_mm": None})
        segs = [p["seg"] for p in placements]
        hosts = sorted(set(s for s in segs if s >= 0))
        row = {"station_mm": round(float(m), 3), "host_segments": hosts,
               "assignment_flip": len(hosts) > 1}
        for i in range(len(seg_vec)):
            qs = np.array([p["xy"] for p in placements if p["seg"] == i and p["xy"][0] is not None])
            if len(qs):
                arc = (qs - pts[i]) @ seg_dir[i]      # arc coordinate from segment start (px)
                row[f"seg{i+1}_candidate_n"] = int(len(qs))
                row[f"seg{i+1}_arc_min_px"] = round(float(arc.min()), 3)
                row[f"seg{i+1}_arc_max_px"] = round(float(arc.max()), 3)
                row[f"seg{i+1}_spread_px"] = round(float(arc.max() - arc.min()), 3)
                row[f"seg{i+1}_xy_min"] = [round(float(qs[:, 0].min()), 2),
                                           round(float(qs[:, 1].min()), 2)]
                row[f"seg{i+1}_xy_max"] = [round(float(qs[:, 0].max()), 2),
                                           round(float(qs[:, 1].max()), 2)]
            else:
                row[f"seg{i+1}_candidate_n"] = 0
        out.append(row)
    return out


def sample_calib_box(sh_box, sv_box, th_box, n_sh=25, n_sv=25, n_th=61, seed=7):
    # deterministic stratified grid (covers the box; loci are smooth)
    shs = np.linspace(*sh_box, n_sh)
    svs = np.linspace(*sv_box, n_sv)
    ths = np.linspace(*th_box, n_th)
    return [(float(a), float(b), float(t)) for a in shs for b in svs for t in ths]


# ---------------------------------------------------------------- rendering
def draw_header(draw, W, title, subtitle, h=74):
    draw.rectangle([0, 0, W, h], fill=(18, 30, 42))
    draw.text((22, 12), title, fill=(236, 244, 250), font=font(26, True))
    draw.text((22, 46), subtitle, fill=(150, 180, 200), font=font(15))


def legend_panel(draw, x, y, w, h, lines):
    draw.rounded_rectangle([x, y, x + w, y + h], radius=10, fill=(245, 248, 250),
                           outline=(120, 140, 155), width=2)
    yy = y + 16
    for item in lines:
        kind = item[0]
        if kind == "text":
            for part in item[1]:
                draw.text((x + 18, yy), part, fill=(30, 45, 60), font=font(15))
                yy += 20
        elif kind == "dot":
            _, text, color = item
            draw.ellipse([x + 18, yy + 3, x + 34, yy + 19], fill=color)
            draw.text((x + 44, yy), text, fill=(30, 45, 60), font=font(15))
            yy += 26
        elif kind == "line":
            _, text, color = item
            draw.line([x + 18, yy + 9, x + 40, yy + 9], fill=color, width=5)
            draw.text((x + 50, yy), text, fill=(30, 45, 60), font=font(15))
            yy += 26
        elif kind == "box":
            _, text, color = item
            draw.rectangle([x + 18, yy + 2, x + 38, yy + 20], outline=color, width=3)
            draw.text((x + 48, yy), text, fill=(30, 45, 60), font=font(15))
            yy += 26
    return yy


def centered_text(d, cx, y, text, fnt, fill):
    w = d.textlength(text, font=fnt)
    d.text((cx - w / 2, y), text, fill=fill, font=fnt)


def draw_angle_diagram(d, cx, cy, r, th_range, th_nom=90.0):
    """Compact schematic of the shared calibration angle box (screen y down)."""
    # axes through origin, kept inside the panel
    d.line([cx - r * 1.5, cy, cx + r * 1.55, cy], fill=(90, 110, 125), width=3)
    d.polygon([(cx + r * 1.55, cy), (cx + r * 1.38, cy - 7), (cx + r * 1.38, cy + 7)],
              fill=(90, 110, 125))
    d.line([cx, cy - r * 1.5, cx, cy + r * 1.6], fill=(90, 110, 125), width=3)
    d.polygon([(cx, cy + r * 1.6), (cx - 7, cy + r * 1.42), (cx + 7, cy + r * 1.42)],
              fill=(90, 110, 125))
    # wedge theta in [lo, hi] measured clockwise from +x (screen coords)
    lo, hi = th_range
    arc = [(cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a)))
           for a in np.linspace(lo, hi, 40)]
    d.polygon([(cx, cy)] + arc, fill=(255, 90, 90, 60))
    d.line(arc, fill=(220, 50, 50), width=3)
    for a in (lo, hi):
        ex = cx + r * math.cos(math.radians(a))
        ey = cy + r * math.sin(math.radians(a))
        d.line([cx, cy, ex, ey], fill=(220, 50, 50, 220), width=2)
    nx = cx + r * math.cos(math.radians(th_nom))
    ny = cy + r * math.sin(math.radians(th_nom))
    d.line([cx, cy, nx, ny], fill=(0, 170, 200, 255), width=4)
    d.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=(30, 45, 60))
    centered_text(d, cx + 18, cy - 34, "H axis · 24 mm ruler", font(15, True), (150, 100, 20))
    d.text((cx + 16, cy + r * 1.6 + 10), "V axis · mm ruler", fill=(0, 120, 150), font=font(15, True))
    d.text((cx + 26, cy + 26), f"theta {lo:.0f}..{hi:.0f} deg", fill=(200, 40, 40), font=font(17, True))
    d.text((cx - 168, cy - r * 1.5 - 44), "ANGLE EVIDENCE (v1 range)", fill=(30, 45, 60), font=font(18, True))
    d.text((cx - 168, cy - r * 1.5 - 20), "pixel fits centre axes at 90.000 deg",
           fill=(80, 100, 115), font=font(14))


def clip_segment_rect(p, q, rect):
    """Cohen-Sutherland clip of segment p-q to rect (x0,y0,x1,y1)."""
    x0, y0, x1, y1 = rect
    p = np.asarray(p, float); q = np.asarray(q, float)
    dx, dy = q - p

    def code(x, y):
        c = 0
        if x < x0: c |= 1
        if x > x1: c |= 2
        if y < y0: c |= 4
        if y > y1: c |= 8
        return c

    cp, cq = code(*p), code(*q)
    while True:
        if cp == 0 and cq == 0:
            return p, q
        if cp & cq:
            return None
        c = cp if cp else cq
        if c & 8:
            t = (y1 - p[1]) / dy if dy else 0
        elif c & 4:
            t = (y0 - p[1]) / dy if dy else 0
        elif c & 2:
            t = (x1 - p[0]) / dx if dx else 0
        else:
            t = (x0 - p[0]) / dx if dx else 0
        pt = p + t * (q - p)
        if c == cp:
            p, cp = pt, code(*pt)
        else:
            q, cq = pt, code(*pt)


def plate_calibration(rgb, ev, out):
    S = 2
    photo = Image.fromarray(rgb).resize((720 * S, 504 * S), Image.Resampling.NEAREST)
    PW, PH = photo.size
    panel_w = 420
    W, H = PW + panel_w, PH + 74
    canvas = Image.new("RGB", (W, H), (238, 242, 246))
    canvas.paste(photo, (0, 74))
    d = ImageDraw.Draw(canvas, "RGBA")
    draw_header(d, W, "GSB-205-2  Field-of-view calibration archive",
                "NS-01 Before transmitted sheet  |  two measured rulers + inter-axis angle range (v1)")
    sy = lambda y: 74 + y * S
    sx = lambda x: x * S

    vr, hr, ang = ev["vertical_ruler"], ev["horizontal_ruler"], ev["included_angle"]
    # ruler ROIs
    d.rectangle([sx(4), sy(52), sx(72), sy(440)], outline=(0, 200, 230), width=3)
    d.rectangle([sx(522), sy(450), sx(648), sy(488)], outline=(255, 160, 30), width=3)
    # vertical ticks
    major_set = set(round(m, 3) for m in vr["major_tick_rows_px"])
    for t in vr["tick_rows_px"]:
        y = sy(t)
        major = round(t, 3) in major_set
        col = (0, 220, 255, 255) if major else (120, 220, 240, 220)
        d.ellipse([sx(48) - 4, y - 4, sx(48) + 4, y + 4], fill=col)
    for label, ep, col, dy_off in [
        ("V0 (50,84) = 0 mm", vr["endpoints_px"][0], (0, 255, 170), -30),
        ("V1 (50,420) = 81 mm", vr["endpoints_px"][1], (0, 255, 170), 18)]:
        x, y = sx(ep[0]), sy(ep[1])
        d.polygon([(x, y - 11), (x + 11, y), (x, y + 11), (x - 11, y)], fill=col, outline=(0, 60, 40))
        d.text((x + 16, y + dy_off), label, fill=col, font=font(17, True),
               stroke_width=2, stroke_fill=(12, 26, 38))
    # horizontal endpoints: labels stacked ABOVE the bar, no collisions
    for label, ep in [("H0 (535,466)", hr["endpoints_px"][0]),
                     ("H1 (635,466)", hr["endpoints_px"][1])]:
        x, y = sx(ep[0]), sy(ep[1])
        d.polygon([(x, y - 11), (x + 11, y), (x, y + 11), (x - 11, y)], fill=(255, 170, 40),
                  outline=(90, 50, 0))
        centered_text(d, x, y - 62, label, font(16, True), (255, 196, 110))
    centered_text(d, sx(585), sy(466) - 92, "H span certified 24 mm", font(18, True), (255, 170, 40))
    # extended axis lines
    d.line([sx(50), sy(70), sx(50), sy(440)], fill=(0, 220, 255, 150), width=2)
    d.line([sx(515), sy(466), sx(655), sy(466)], fill=(255, 170, 40, 150), width=2)

    px0 = PW + 24
    panel_w_inner = panel_w - 40
    lines = [("text", [
        "CALIBRATION v1 - SAME FOV",
        "",
        f"H ruler: {hr['span_px']:.0f} px = {hr['certified_length_mm']:.0f} mm",
        f"  s_H nominal {hr['scale_nominal_mm_per_px']:.4f} mm/px",
        f"  box {hr['scale_interval_mm_per_px'][0]:.4f}..",
        f"  {hr['scale_interval_mm_per_px'][1]:.4f}",
        f"  axis orient {hr['axis_orientation_signed_deg']:+.3f} deg",
        "",
        f"V ruler: {vr['span_px']:.0f} px, labels 0..81",
        f"  tick lattice {vr['tick_lattice_pitch_px_per_interval']:.2f} px/interval",
        f"  label regression {vr['label_regression_mm_per_px']:.4f} mm/px",
        f"  s_V box {vr['scale_interval_mm_per_px'][0]:.4f}..",
        f"  {vr['scale_interval_mm_per_px'][1]:.4f} mm/px",
        f"  axis orient {vr['axis_orientation_signed_deg']:+.3f} deg",
        "",
        f"theta nominal {ang['nominal_archive_deg']:.0f} deg,",
        f"ARCHIVE RANGE "
        f"{ang['archived_range_deg'][0]:.0f}..{ang['archived_range_deg'][1]:.0f} deg",
        "shared by every route segment",
        "",
        "Third diagonal ruler solves",
        "theta via the oblique metric.",
    ])]
    legend_panel(d, px0, 96, panel_w_inner, H - 120, lines)
    # angle schematic in the free lower panel area
    draw_angle_diagram(d, px0 + panel_w_inner / 2 - 14, H - 252, 62,
                       tuple(ang["archived_range_deg"]), ang["nominal_archive_deg"])
    canvas.save(out)


def plate_route(rgb, route, gua, out):
    S = 2
    photo = Image.fromarray(rgb).resize((720 * S, 504 * S), Image.Resampling.NEAREST)
    PW, PH = photo.size
    panel_w = 400
    W, H = PW + panel_w, PH + 74
    canvas = Image.new("RGB", (W, H), (238, 242, 246))
    canvas.paste(photo, (0, 74))
    d = ImageDraw.Draw(canvas, "RGBA")
    draw_header(d, W, "Selected original line P-205 — kinked patrol route",
                "Chosen from SnowSection ordinary measurement lines (Measured section distance)")
    sx = lambda x: x * S
    sy = lambda y: 74 + y * S
    # detector gaps
    for (x0, y0, x1, y1), tag in [((324, 211, 342, 253), "GAP-1"), ((485, 331, 497, 362), "GAP-2")]:
        d.rectangle([sx(x0), sy(y0), sx(x1), sy(y1)], outline=(255, 60, 200, 220), width=3)
        d.text((sx(x0), sy(y0) - 22), tag, fill=(255, 90, 210), font=font(15, True))
    pts = route["points_px"]
    pscaled = [(sx(x), sy(y)) for x, y in pts]
    d.line(pscaled, fill=(10, 20, 30, 255), width=11, joint="curve")
    d.line(pscaled, fill=(255, 230, 60, 255), width=6, joint="curve")
    # mileage stations at 10 mm grid (nominal app scale); dots every 10,
    # numeric labels every 20 with alternating perpendicular offsets.
    seg_len_mm = [math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) * APP_SCALE_MM_PER_PX
                  for i in range(len(pts) - 1)]
    total_nom = sum(seg_len_mm)

    def chainage_point(m):
        cum = 0.0
        for i, li in enumerate(seg_len_mm):
            if m <= cum + li + 1e-9:
                t = (m - cum) / li
                x = pts[i][0] + t * (pts[i + 1][0] - pts[i][0])
                y = pts[i][1] + t * (pts[i + 1][1] - pts[i][1])
                dx = (pts[i + 1][0] - pts[i][0]) / math.hypot(pts[i + 1][0] - pts[i][0],
                                                                 pts[i + 1][1] - pts[i][1])
                dy = (pts[i + 1][1] - pts[i][1]) / math.hypot(pts[i + 1][0] - pts[i][0],
                                                                 pts[i + 1][1] - pts[i][1])
                return x, y, -dy, dx
            cum += li
        return pts[-1][0], pts[-1][1], 0.0, 1.0

    vertex_canvas = [(sx(x), sy(y)) for x, y in pts]
    for k, m in enumerate(range(0, int(math.floor(total_nom / 10)) * 10 + 1, 10)):
        x, y, nx, ny = chainage_point(float(m))
        X, Y = sx(x), sy(y)
        near_vertex = any(math.hypot(X - vx, Y - vy) < 34 for vx, vy in vertex_canvas)
        d.ellipse([X - 6, Y - 6, X + 6, Y + 6], fill=(255, 255, 255, 255), outline=(20, 30, 40), width=2)
        if m % 20 == 0 and not near_vertex:
            side = 1 if (k // 2) % 2 == 0 else -1
            lx, ly = X + nx * 26 * side, Y + ny * 26 * side - 8
            d.text((lx, ly), f"{m}", fill=(15, 25, 35), font=font(16, True),
                   anchor="mm", stroke_width=3, stroke_fill=(238, 242, 246))
    # vertices with collision-aware callouts: (label offset, leader end offset)
    vtags = ["P0 START\n(100,118)", "P1 CORNER\n(240,305)", "P2 END\n(540,175)"]
    vcols = [(0, 230, 140), (255, 90, 90), (0, 180, 255)]
    vpos = [((-168, -58), (150, 30)), ((22, 24), (-6, 8)), ((22, -64), (-6, 40))]
    for i, ((x, y), tag, col, (off, lead)) in enumerate(
            zip(pts, vtags, vcols, vpos)):
        X, Y = sx(x), sy(y)
        r = 13 if i == CORNER else 10
        d.ellipse([X - r, Y - r, X + r, Y + r], fill=col + (255,), outline=(10, 20, 30), width=3)
        tx, ty = X + off[0], Y + off[1]
        d.line([X, Y, tx + lead[0], ty + lead[1]], fill=col + (210,), width=2)
        d.text((tx, ty), tag, fill=col, font=font(17, True),
               stroke_width=3, stroke_fill=(12, 26, 38))

    px0 = PW + 24
    s1, s2 = gua["segments_joint_envelope"]
    lines = [("text", [
        "ROUTE P-205 (archived original line)",
        f"P0 {pts[0]}", f"P1 {pts[1]}  <- corner", f"P2 {pts[2]}",
        "",
        f"pixel lengths: {math.hypot(140,187):.1f} + {math.hypot(300,-130):.1f} px",
        f"nominal total @0.24: {total_nom:.2f} mm",
        "",
        "JOINT v1 guarantee (one calibration):",
        f"  L in [{gua['L_lo_mm']:.2f}, {gua['L_hi_mm']:.2f}] mm",
        f"  naive stacked upper: {gua['naive_stacked_upper_mm']:.2f} mm",
        f"  corner chainage M1 in",
        f"  [{gua['corner_chainage_lo_mm']:.2f}, {gua['corner_chainage_hi_mm']:.2f}] mm",
        "",
        f"acceptance limit L* = {route['acceptance_limit_mm']:.0f} mm",
        f"verdict: { {'guaranteed_pass':'GUARANTEED PASS','definite_exceed':'DEFINITELY OVER','indeterminate_needs_diagonal':'INDETERMINATE'}[route['verdict']] }",
        "",
        "Magenta outlines = detector",
        "support gaps (route clears both).",
        "White dots = 10 mm mileage stations",
        "at the recorded 0.24 scale.",
    ]), ("line", "route P-205", (255, 230, 60, 255)),
        ("dot", "corner P1", (255, 90, 90)),
        ("box", "detector gap", (255, 60, 200))]
    legend_panel(d, px0, 96, panel_w - 40, H - 120, lines)
    canvas.save(out)


def plate_corner(rgb, route, stations, gua, out):
    x0, y0, x1, y1 = 150, 215, 370, 385
    crop = rgb[y0:y1, x0:x1]
    SC = 5
    photo = Image.fromarray(crop).resize(((x1 - x0) * SC, (y1 - y0) * SC), Image.Resampling.NEAREST)
    PW, PH = photo.size
    panel_w = 430
    W, H = PW + panel_w, PH + 74
    canvas = Image.new("RGB", (W, H), (238, 242, 246))
    canvas.paste(photo, (0, 74))
    d = ImageDraw.Draw(canvas, "RGBA")
    draw_header(d, W, "Corner-side mileage ambiguity — possible segments on the original sheet",
                f"Zoom x[{x0},{x1}] y[{y0},{y1}]  |  chainage band M1 in "
                f"[{gua['corner_chainage_lo_mm']:.1f},{gua['corner_chainage_hi_mm']:.1f}] mm")
    sx = lambda x: (x - x0) * SC
    sy = lambda y: 74 + (y - y0) * SC
    pts = route["points_px"]
    crop_rect = (x0, y0, x1, y1)
    # draw only the parts of the route inside the zoom crop (no header bleed)
    for i in range(len(pts) - 1):
        clipped = clip_segment_rect(pts[i], pts[i + 1], crop_rect)
        if clipped is None:
            continue
        a, b = clipped
        seg_canvas = [(sx(a[0]), sy(a[1])), (sx(b[0]), sy(b[1]))]
        d.line(seg_canvas, fill=(10, 20, 30, 255), width=9)
        d.line(seg_canvas, fill=(255, 230, 60, 255), width=5)

    # highlight the aggregated candidate zones for the AMBIGUOUS mileages only:
    # one thick possible-segment band on each leg around the corner.
    amb = [r for r in stations if r.get("assignment_flip")]
    P = np.asarray(pts, float)
    for seg_i, col in [(0, (255, 70, 70, 150)), (1, (255, 165, 0, 150))]:
        amins = [r.get(f"seg{seg_i+1}_arc_min_px") for r in amb]
        amaxs = [r.get(f"seg{seg_i+1}_arc_max_px") for r in amb]
        amins = [a for a in amins if a is not None]
        amaxs = [a for a in amaxs if a is not None]
        if not amins:
            continue
        a, b = min(amins), max(amaxs)
        vec = np.diff(P, axis=0)[seg_i]
        Lp = np.linalg.norm(vec)
        dirv = vec / Lp
        A = P[seg_i] + dirv * a
        B = P[seg_i] + dirv * b
        d.line([(sx(A[0]), sy(A[1])), (sx(B[0]), sy(B[1]))], fill=col, width=26)
        d.line([(sx(A[0]), sy(A[1])), (sx(B[0]), sy(B[1]))], fill=(255, 255, 255, 130), width=3)
        # end caps
        for E in (A, B):
            d.ellipse([sx(E[0]) - 5, sy(E[1]) - 5, sx(E[0]) + 5, sy(E[1]) + 5], fill=col[:3] + (255,))

    # nominal (0.24 / theta=90) chainage points for the ambiguous mileages
    lens_nom = [math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) * APP_SCALE_MM_PER_PX
                for i in range(2)]

    def nominal_point(m):
        cum = 0.0
        for i, li in enumerate(lens_nom):
            if m <= cum + li + 1e-9:
                t = (m - cum) / li
                return (pts[i][0] + t * (pts[i + 1][0] - pts[i][0]),
                        pts[i][1] + t * (pts[i + 1][1] - pts[i][1]))
            cum += li
        return pts[-1]

    # staggered callout chips with leader lines (labels never pile on the corner)
    chip_x, chip_w, chip_h, gap = 560, 505, 42, 14
    chip_y0 = 600
    for i, r in enumerate(amb):
        m = r["station_mm"]
        qx, qy = nominal_point(m)
        QX, QY = sx(qx), sy(qy)
        cy_chip = chip_y0 + i * (chip_h + gap)
        d.line([QX, QY, chip_x - 10, cy_chip + chip_h / 2], fill=(255, 255, 255, 230), width=2)
        d.ellipse([QX - 6, QY - 6, QX + 6, QY + 6], fill=(255, 255, 255, 255), outline=(20, 30, 40), width=2)
        d.rounded_rectangle([chip_x, cy_chip, chip_x + chip_w, cy_chip + chip_h], radius=8,
                            fill=(18, 30, 42, 235), outline=(255, 255, 255, 220), width=2)
        d.text((chip_x + 14, cy_chip + 9),
               f"m = {m:g} mm  ->  could lie on leg 1 (red) or leg 2 (orange)",
               fill=(255, 255, 255), font=font(16, True))
    # corner marker + label kept clear of the callout cluster
    cx, cy = sx(pts[CORNER][0]), sy(pts[CORNER][1])
    d.ellipse([cx - 12, cy - 12, cx + 12, cy + 12], fill=(255, 60, 60, 255), outline=(255, 255, 255, 255), width=3)
    d.rounded_rectangle([40, 838, 500, 892], radius=8, fill=(18, 30, 42, 220), outline=(255, 90, 90), width=2)
    d.text((54, 848), "P1 corner = definite archived pixel (240,305)", fill=(255, 150, 150), font=font(16, True))
    d.text((54, 872), "the uncertain quantity is the MILEAGE reaching P1", fill=(220, 230, 240), font=font(14))

    px0 = PW + 24
    txt = ["AMBIGUOUS MILEAGES (same chainage", "can map to EITHER side of P1):", ""]
    for r in amb:
        txt.append(f"m = {r['station_mm']:g} mm  -> segments {r['host_segments']}")
    txt += ["", "RED thick band = possible segment", "on leg P0-P1 for those mileages.",
            "ORANGE thick band = possible segment", "on leg P1-P2.",
            "", "P1 itself stays a definite archived", "image point; the MILEAGE at the",
            "corner is the uncertain quantity.", "",
            "Next shift: re-point the red and", "orange bands on the original sheet,",
            "do not assign the chainage until", "the diagonal ruler tightens theta."]
    lines = [("text", txt),
             ("line", "leg1 candidate zone", (255, 70, 70, 255)),
             ("line", "leg2 candidate zone", (255, 165, 0, 255)),
             ("dot", "corner P1", (255, 60, 60))]
    legend_panel(d, px0, 96, panel_w - 40, H - 120, lines)
    canvas.save(out)


def plate_ambiguity_full(rgb, route, stations, gua, out):
    """Full original sheet with the corner-side possible segments marked."""
    S = 2
    photo = Image.fromarray(rgb).resize((720 * S, 504 * S), Image.Resampling.NEAREST)
    PW, PH = photo.size
    panel_w = 380
    W, H = PW + panel_w, PH + 74
    canvas = Image.new("RGB", (W, H), (238, 242, 246))
    canvas.paste(photo, (0, 74))
    d = ImageDraw.Draw(canvas, "RGBA")
    draw_header(d, W, "Full original sheet — corner ambiguity segments marked",
                "Same 720x504 source photo; red/orange bands are the possible segments for mileage m=55..58")
    sx = lambda x: x * S
    sy = lambda y: 74 + y * S
    pts = route["points_px"]
    d.line([(sx(x), sy(y)) for x, y in pts], fill=(10, 20, 30, 220), width=8)
    d.line([(sx(x), sy(y)) for x, y in pts], fill=(255, 230, 60, 230), width=4)
    amb = [r for r in stations if r.get("assignment_flip")]
    P = np.asarray(pts, float)
    for seg_i, col in [(0, (255, 70, 70, 210)), (1, (255, 165, 0, 210))]:
        amins = [r.get(f"seg{seg_i+1}_arc_min_px") for r in amb]
        amaxs = [r.get(f"seg{seg_i+1}_arc_max_px") for r in amb]
        amins = [a for a in amins if a is not None]
        amaxs = [a for a in amaxs if a is not None]
        if not amins:
            continue
        a, b = min(amins), max(amaxs)
        vec = np.diff(P, axis=0)[seg_i]
        dirv = vec / np.linalg.norm(vec)
        A = P[seg_i] + dirv * a
        B = P[seg_i] + dirv * b
        d.line([(sx(A[0]), sy(A[1])), (sx(B[0]), sy(B[1]))], fill=col, width=22)
    cx, cy = sx(pts[CORNER][0]), sy(pts[CORNER][1])
    d.ellipse([cx - 26, cy - 26, cx + 26, cy + 26], outline=(255, 60, 60, 255), width=4)
    d.ellipse([cx - 11, cy - 11, cx + 11, cy + 11], fill=(255, 60, 60, 255), outline=(255, 255, 255), width=3)
    d.text((cx + 30, cy - 30), "P1 corner\nsame mileage may\nfall on either side",
           fill=(255, 90, 90), font=font(18, True), stroke_width=3, stroke_fill=(12, 26, 38))
    # endpoint markers
    for i, col in [(0, (0, 230, 140)), (2, (0, 180, 255))]:
        X, Y = sx(pts[i][0]), sy(pts[i][1])
        d.ellipse([X - 9, Y - 9, X + 9, Y + 9], fill=col + (255,), outline=(10, 20, 30), width=3)
    px0 = PW + 22
    lines = [("text", [
        "FULL-SHEET AMBIGUITY MARK",
        "",
        "Frozen route P-205 (yellow).",
        "Corner P1 = (240,305) is a",
        "definite archived pixel.",
        "",
        f"Corner mileage M1 in",
        f"[{gua['corner_chainage_lo_mm']:.2f},",
        f" {gua['corner_chainage_hi_mm']:.2f}] mm",
        "",
        "Ambiguous chainages:",
        "  m = 55, 56, 57, 58 mm",
        "",
        "RED band: possible segment",
        "on P0-P1 (before corner).",
        "ORANGE band: possible",
        "segment on P1-P2 (after).",
        "",
        "Exact candidate arcs and",
        "per-station spreads:",
        "records/stations-p205-v1.csv",
        "Zoomed callouts:",
        "annotated/03-corner-",
        "ambiguity.png",
        "",
        "Re-point both bands on the",
        "original sheet; do not fix",
        "these mileages until the",
        "diagonal ruler recheck.",
    ]), ("line", "leg1 possible segment", (255, 70, 70, 255)),
        ("line", "leg2 possible segment", (255, 165, 0, 255)),
        ("dot", "P1 corner", (255, 60, 60))]
    legend_panel(d, px0, 96, panel_w - 36, H - 120, lines)
    canvas.save(out)


def plate_envelope(route, gua, ev, out):
    W, H = 1500, 900
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    d.text((40, 26), "P-205 total length vs shared calibration angle theta (v1 box)",
           fill=(20, 35, 50), font=font(28, True))
    d.text((40, 62), "Scales s_H,s_V span their ruler intervals; the band is the joint envelope "
                      "(ONE calibration tuple per evaluation).",
           fill=(80, 100, 115), font=font(17))
    ml, mr, mt, mb = 90, 60, 120, 150
    x0, x1 = ml, W - mr
    y0, y1 = mt, H - mb
    th_lo, th_hi = ANGLE_RANGE_DEG
    L_lo, L_hi = gua["L_lo_mm"] - 1.5, gua["naive_stacked_upper_mm"] + 1.5
    # include limit in range
    L_lo = min(L_lo, route["acceptance_limit_mm"] - 2)
    L_hi = max(L_hi, route["acceptance_limit_mm"] + 2)

    def X(th): return x0 + (th - th_lo) / (th_hi - th_lo) * (x1 - x0)
    def Y(L): return y1 - (L - L_lo) / (L_hi - L_lo) * (y1 - y0)

    d.rectangle([x0, y0, x1, y1], outline=(180, 195, 205), width=2)
    for th in range(int(th_lo), int(th_hi) + 1):
        x = X(th)
        d.line([x, y0, x, y1], fill=(235, 240, 244), width=1)
        d.text((x - 12, y1 + 12), f"{th}", fill=(60, 80, 95), font=font(16))
    for Lval in np.linspace(math.ceil(L_lo * 2) / 2, math.floor(L_hi * 2) / 2, 12):
        y = Y(Lval)
        d.line([x0, y, x1, y], fill=(235, 240, 244), width=1)
        d.text((x0 - 58, y - 10), f"{Lval:.1f}", fill=(60, 80, 95), font=font(15))
    d.text((x1 - 120, y1 + 42), "theta (deg)", fill=(30, 45, 60), font=font(18, True))
    d.text((24, y0 - 30), "total length (mm)", fill=(30, 45, 60), font=font(18, True))

    # per-theta joint envelope over scales
    sh_box = ev["horizontal_ruler"]["scale_interval_mm_per_px"]
    sv_box = ev["vertical_ruler"]["scale_interval_mm_per_px"]
    pts = np.asarray(route["points_px"], float)
    ds = np.diff(pts, axis=0)
    env_lo, env_hi, nom = [], [], []
    for th in np.linspace(th_lo, th_hi, 121):
        lows, highs = [], []
        for sh in np.linspace(*sh_box, 21):
            for sv in np.linspace(*sv_box, 21):
                L = sum(seg_length_mm(float(dx), float(dy), sh, sv, th) for dx, dy in ds)
                lows.append(L); highs.append(L)
        env_lo.append(min(lows)); env_hi.append(max(highs))
        nom.append(sum(seg_length_mm(float(dx), float(dy), APP_SCALE_MM_PER_PX,
                                      APP_SCALE_MM_PER_PX, th) for dx, dy in ds))
    # envelope band
    poly = [(X(th_lo + i * (th_hi - th_lo) / 120), Y(env_hi[i])) for i in range(121)]
    poly += [(X(th_lo + i * (th_hi - th_lo) / 120), Y(env_lo[i])) for i in range(120, -1, -1)]
    d.polygon(poly, fill=(120, 170, 220, 90))
    d.line([(X(th_lo + i * (th_hi - th_lo) / 120), Y(env_hi[i])) for i in range(121)],
           fill=(30, 90, 170), width=3)
    d.line([(X(th_lo + i * (th_hi - th_lo) / 120), Y(env_lo[i])) for i in range(121)],
           fill=(30, 90, 170), width=3)
    d.line([(X(th_lo + i * (th_hi - th_lo) / 120), Y(nom[i])) for i in range(121)],
           fill=(20, 120, 70), width=3)
    # naive stacked
    Lnaive = gua["naive_stacked_upper_mm"]
    d.line([x0, Y(Lnaive), x1, Y(Lnaive)], fill=(200, 120, 30), width=3)
    d.text((x0 + 12, Y(Lnaive) - 28), f"naive per-segment stacked upper {Lnaive:.2f} mm "
                                      f"(inconsistent: different theta per leg)",
           fill=(170, 95, 20), font=font(16, True))
    # guarantee max
    Lmax = gua["L_hi_mm"]
    d.line([x0, Y(Lmax), x1, Y(Lmax)], fill=(200, 40, 40), width=2)
    d.text((x0 + 12, Y(Lmax) + 8), f"JOINT guarantee upper L_max = {Lmax:.2f} mm "
                                    f"(one shared calibration)",
           fill=(190, 30, 30), font=font(18, True), stroke_width=2, stroke_fill=(255, 255, 255))
    # limit
    Lstar = route["acceptance_limit_mm"]
    yL = Y(Lstar)
    d.line([x0, yL, x1, yL], fill=(0, 140, 90), width=4)
    d.text((x1 - 330, yL - 30), f"GIVEN LIMIT L* = {Lstar:.0f} mm", fill=(0, 120, 80), font=font(20, True))
    d.text((x0 + 12, yL + 10), "pass line: the whole joint envelope must stay below this",
           fill=(0, 110, 75), font=font(15))
    # cancellation note
    d.text((x0 + 12, y0 + 14),
           "Total stays nearly flat across theta: the two opposite-sense legs lengthen/shorten "
           "against each other under the SAME theta.",
           fill=(70, 90, 105), font=font(16))
    verdict_col = (0, 120, 80) if Lmax <= Lstar else (190, 30, 30)
    verdict = (f"GUARANTEED PASS  -  joint L_max {Lmax:.2f} <= L* {Lstar:.0f} mm "
               f"(margin {Lstar - Lmax:.2f} mm)") if Lmax <= Lstar else \
        f"CANNOT GUARANTEE WITH v1  -  L_max {Lmax:.2f} > L* {Lstar:.0f} mm; wait for diagonal ruler"
    d.rounded_rectangle([40, H - 66, 1230, H - 14], radius=10, fill=verdict_col)
    d.text((62, H - 56), verdict, fill=(255, 255, 255), font=font(23, True))
    canvas.save(out)


# ---------------------------------------------------------------- main
def main():
    rgb = np.asarray(Image.open(EVIDENCE_PNG).convert("RGB"))
    photo_sha = sha256_file(EVIDENCE_PNG)
    ev = detect_rulers(rgb)
    (RECORDS / "ruler-evidence.json").write_text(
        json.dumps({"photo": str(EVIDENCE_PNG.relative_to(ROOT)), "photo_sha256": photo_sha,
                    **ev}, ensure_ascii=False, indent=2), encoding="utf-8")

    sh_box = ev["horizontal_ruler"]["scale_interval_mm_per_px"]
    sv_box = ev["vertical_ruler"]["scale_interval_mm_per_px"]
    th_box = ANGLE_RANGE_DEG

    gua = envelope(ROUTE_POINTS, sh_box, sv_box, th_box)
    gua["angle_range_sensitivity"] = sensitivity_table(ROUTE_POINTS, sh_box, sv_box)
    gua["limit_cross_table"] = limit_cross_table(gua)
    # nominal readings
    nom_app = nominal_lengths(ROUTE_POINTS, APP_SCALE_MM_PER_PX, APP_SCALE_MM_PER_PX, 90.0)
    nom_ruler = nominal_lengths(
        ROUTE_POINTS, ev["horizontal_ruler"]["scale_nominal_mm_per_px"],
        ev["vertical_ruler"]["scale_nominal_from_label_span_mm_per_px"], 90.0)

    # station analysis: fine 1 mm scan across a window around the corner band
    mc_lo, mc_hi = gua["corner_chainage_lo_mm"], gua["corner_chainage_hi_mm"]
    total_nom_app = sum(nom_app)
    grid_top = math.floor(total_nom_app / STATION_GRID_MM) * STATION_GRID_MM
    grid_m = list(np.arange(0, grid_top + 0.1, STATION_GRID_MM))
    fine_m = [float(m) for m in range(int(math.floor(mc_lo)) - 1, int(math.ceil(mc_hi)) + 2)]
    m_values = sorted(set([round(float(m), 3) for m in grid_m] + fine_m))
    samples = sample_calib_box(sh_box, sv_box, th_box)
    stations = station_loci(ROUTE_POINTS, m_values, samples)

    amb = [r for r in stations if r["assignment_flip"]]
    Lmax, Lmin, Lstar = gua["L_hi_mm"], gua["L_lo_mm"], LIMIT_MM
    if Lmax <= Lstar:
        verdict = "guaranteed_pass"
        verdict_zh = "在 v1 联合标定包络下可保证全长不超过给定尺寸"
    elif Lmin > Lstar:
        verdict = "definite_exceed"
        verdict_zh = "所有可能标定下全长均超过给定尺寸"
    else:
        verdict = "indeterminate_needs_diagonal"
        verdict_zh = "v1 标定不能保证；需对角尺收紧夹角后重核"
    gua.update({
        "limit_mm": Lstar,
        "verdict": verdict,
        "verdict_zh": verdict_zh,
        "margin_to_limit_mm": round(Lstar - Lmax, 4),
        "nominal_app_scale_segment_mm": [round(x, 4) for x in nom_app],
        "nominal_app_scale_total_mm": round(sum(nom_app), 4),
        "nominal_ruler_reading_segment_mm": [round(x, 4) for x in nom_ruler],
        "nominal_ruler_reading_total_mm": round(sum(nom_ruler), 4),
        "angle_sensitivity": {
            "note": "Shared theta moves the two opposite-sense legs in opposite directions; "
                    "the joint total extremum uses ONE theta for both legs.",
            "leg1_length_at_theta_87_nominal_scales_mm": round(seg_length_mm(140, 187, 0.24, 0.24, 87), 3),
            "leg1_length_at_theta_93_nominal_scales_mm": round(seg_length_mm(140, 187, 0.24, 0.24, 93), 3),
            "leg2_length_at_theta_87_nominal_scales_mm": round(seg_length_mm(300, -130, 0.24, 0.24, 87), 3),
            "leg2_length_at_theta_93_nominal_scales_mm": round(seg_length_mm(300, -130, 0.24, 0.24, 93), 3),
        },
        "ambiguous_stations_mm": [r["station_mm"] for r in amb],
    })
    (RECORDS / "guarantee-p205-v1.json").write_text(
        json.dumps(gua, ensure_ascii=False, indent=2), encoding="utf-8")

    route_record = {
        "schema": "gsb205-route-v1",
        "route_id": ROUTE_ID,
        "name_zh": ROUTE_NAME,
        "selected_from": "SnowSection workbench ordinary measurement line "
                         "(operation 'distance' / Measured section distance), saved result linked in workbench-bindings.json",
        "photo": str(EVIDENCE_PNG.relative_to(ROOT)),
        "photo_sha256": photo_sha,
        "coordinate_convention": "zero-based pixel centres [x,y], y down, decoded detector plane",
        "points_px": ROUTE_POINTS,
        "corner_index": CORNER,
        "segment_vectors_px": [[ROUTE_POINTS[i+1][0]-ROUTE_POINTS[i][0],
                               ROUTE_POINTS[i+1][1]-ROUTE_POINTS[i][1]] for i in range(len(ROUTE_POINTS)-1)],
        "segment_pixel_lengths": [round(float(math.hypot(
            ROUTE_POINTS[i+1][0]-ROUTE_POINTS[i][0],
            ROUTE_POINTS[i+1][1]-ROUTE_POINTS[i][1])), 4) for i in range(len(ROUTE_POINTS)-1)],
        "acceptance_limit_mm": Lstar,
        "limit_provenance": ("Given dimension carried by the GSB-205-2 handoff brief; the brief names "
                             "'the given dimension' without a numeric value, so this package fixes "
                             "L*=140 mm as the archived patrol envelope and the recheck script accepts "
                             "the work-order value to replace it."),
        "station_grid_mm": STATION_GRID_MM,
        "calibration_record": "calibration-v1.json",
        "guarantee_record": "guarantee-p205-v1.json",
        "verdict": verdict,
    }
    (RECORDS / "route-p205-v1.json").write_text(
        json.dumps(route_record, ensure_ascii=False, indent=2), encoding="utf-8")
    calib_record = {
        "schema": "gsb205-joint-calibration-v1",
        "created_for": ROUTE_ID,
        "photo": str(EVIDENCE_PNG.relative_to(ROOT)),
        "photo_sha256": photo_sha,
        "model": ("Joint oblique ruler-basis calibration. Each calibration realization is one tuple "
                  "(s_H, s_V, theta) drawn from the archived box below and is applied to EVERY segment "
                  "of the route. Segment metric: L_i=sqrt((s_H dx_i)^2+(s_V dy_i)^2+2 s_H s_V dx_i dy_i cos(theta)). "
                  "The third diagonal ruler will solve theta (and tighten the scales) via the same metric."),
        "box": {"s_H_mm_per_px": sh_box, "s_V_mm_per_px": sv_box, "theta_deg": th_box,
                "theta_nominal_deg": ANGLE_NOM_DEG},
        "ruler_evidence": ev,
        "superseded_by": None,
    }
    (RECORDS / "calibration-v1.json").write_text(
        json.dumps(calib_record, ensure_ascii=False, indent=2), encoding="utf-8")

    # stations CSV
    csv_path = RECORDS / "stations-p205-v1.csv"
    cols = ["station_mm", "host_segments", "assignment_flip",
            "seg1_candidate_n", "seg1_arc_min_px", "seg1_arc_max_px", "seg1_spread_px",
            "seg2_candidate_n", "seg2_arc_min_px", "seg2_arc_max_px", "seg2_spread_px"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in stations:
            w.writerow(r)
    (RECORDS / "stations-p205-v1.json").write_text(
        json.dumps(stations, ensure_ascii=False, indent=2), encoding="utf-8")

    plate_calibration(rgb, ev, ANNOT / "01-calibration-evidence.png")
    plate_route(rgb, route_record, gua, ANNOT / "02-route-overview.png")
    plate_corner(rgb, route_record, stations, gua, ANNOT / "03-corner-ambiguity.png")
    plate_ambiguity_full(rgb, route_record, stations, gua, ANNOT / "05-ambiguity-fullsheet.png")
    plate_envelope(route_record, gua, ev, ANNOT / "04-guarantee-envelope.png")

    # console summary
    print("photo sha256", photo_sha[:16], "size", rgb.shape)
    print("H span px", hr_span := ev["horizontal_ruler"]["span_px"],
          "sH box", sh_box, "nom", ev["horizontal_ruler"]["scale_nominal_mm_per_px"])
    print("V span px", ev["vertical_ruler"]["span_px"],
          "sV box", sv_box, "label fit", ev["vertical_ruler"]["label_regression_mm_per_px"])
    print("angles H/V/detected-included:", ev["horizontal_ruler"]["detected_axis_angle_deg_mod180"],
          ev["vertical_ruler"]["detected_axis_angle_deg_mod180"], ev["included_angle"]["detected_from_axes_deg"])
    print("route pixel lengths", route_record["segment_pixel_lengths"])
    print("nominal app total mm", gua["nominal_app_scale_total_mm"],
          "ruler-reading total", gua["nominal_ruler_reading_total_mm"])
    print("JOINT envelope L", gua["L_lo_mm"], gua["L_hi_mm"], "at", gua["L_max_calibration"])
    print("naive stacked upper", gua["naive_stacked_upper_mm"])
    print("corner chainage band", mc_lo, mc_hi)
    print("ambiguous stations", amb)
    print("verdict", verdict, "margin", gua["margin_to_limit_mm"])
    print("wrote records + plates to", ROOT)


if __name__ == "__main__":
    sys.exit(main())

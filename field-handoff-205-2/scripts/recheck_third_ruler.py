#!/usr/bin/env python3
"""Re-check the FROZEN selected route P-205 when the third (diagonal) ruler arrives.

The original calibration v1 and the original route record are never modified;
this script reads them, solves the inter-axis angle theta from a measured
diagonal ruler via the same oblique metric, re-runs the JOINT guarantee for the
same archived pixel line, and reports (a) pass/fail against the work-order
limit and (b) which mileage points are now definitively locatable.

Diagonal ruler input JSON (e.g. records/diagonal-ruler-example.json):
{
  "schema": "gsb205-diagonal-ruler-v1",
  "endpoints_px": [[x0, y0], [x1, y1]],
  "known_length_mm": 40.0,
  "endpoint_half_bound_px": 0.5,
  "length_half_bound_mm": 0.1,
  "note": "third measured ruler photographed diagonally in the same FOV"
}

Usage:
  python3 recheck_third_ruler.py records/diagonal-ruler-205-2.json [--limit 140]
  python3 recheck_third_ruler.py --selftest
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import run_analysis as ra  # noqa: E402

RECORDS = ROOT / "records"


def solve_theta_from_diagonal(diag: dict, calib: dict):
    """Solve theta interval from the diagonal ruler under the v1 scale boxes."""
    (x0, y0), (x1, y1) = diag["endpoints_px"]
    dx0, dy0 = x1 - x0, y1 - y0
    eps = float(diag.get("endpoint_half_bound_px", 0.5))
    m0 = float(diag["known_length_mm"])
    dm = float(diag.get("length_half_bound_mm", 0.0))
    sh_lo, sh_hi = calib["box"]["s_H_mm_per_px"]
    sv_lo, sv_hi = calib["box"]["s_V_mm_per_px"]

    dxs = np.linspace(dx0 - 2 * eps, dx0 + 2 * eps, 25)
    dys = np.linspace(dy0 - 2 * eps, dy0 + 2 * eps, 25)
    ms = np.linspace(m0 - dm, m0 + dm, 11)
    shs = np.linspace(sh_lo, sh_hi, 15)
    svs = np.linspace(sv_lo, sv_hi, 15)

    thetas, rejected = [], 0
    for dx in dxs:
        for dy in dys:
            for m in ms:
                for sh in shs:
                    for sv in svs:
                        qh, qv = sh * dx, sv * dy
                        denom = 2 * qh * qv
                        if abs(denom) < 1e-9:
                            rejected += 1
                            continue
                        cos_t = (m * m - qh * qh - qv * qv) / denom
                        if -1.000001 <= cos_t <= 1.000001:
                            thetas.append(math.degrees(math.acos(max(-1, min(1, cos_t)))))
                        else:
                            rejected += 1
    if not thetas:
        raise SystemExit(
            "The diagonal ruler cannot be reconciled with the v1 scale boxes: no theta "
            "satisfies the oblique metric. Re-check the diagonal endpoints/length or the "
            "two axis rulers; do not overwrite calibration-v1.")
    return {
        "theta_solved_interval_deg": [round(min(thetas), 4), round(max(thetas), 4)],
        "theta_samples": len(thetas), "rejected_combinations": rejected,
        "diagonal_vector_px": [round(dx0, 3), round(dy0, 3)],
        "diagonal_length_mm": m0,
    }


def run_recheck(diag_path: Path | None, limit_override: float | None, selftest: bool):
    calib = json.loads((RECORDS / "calibration-v1.json").read_text(encoding="utf-8"))
    route = json.loads((RECORDS / "route-p205-v1.json").read_text(encoding="utf-8"))
    points = route["points_px"]
    sh_box = calib["box"]["s_H_mm_per_px"]
    sv_box = calib["box"]["s_V_mm_per_px"]
    v1_theta = tuple(calib["box"]["theta_deg"])
    limit = float(limit_override if limit_override is not None else route["acceptance_limit_mm"])

    if selftest:
        # Synthetic diagonal with a KNOWN theta; exercises the solver only.
        true_theta = 89.2
        sh = sv = 0.24
        dx, dy = 260.0, 150.0
        m_true = ra.seg_length_mm(dx, dy, sh, sv, true_theta)
        diag = {"schema": "gsb205-diagonal-ruler-v1-selftest",
                "endpoints_px": [[120, 380], [120 + dx, 380 + dy]],
                "known_length_mm": round(m_true, 4),
                "endpoint_half_bound_px": 0.0, "length_half_bound_mm": 0.0,
                "note": "SELF-TEST synthetic diagonal; not field evidence"}
        solved = solve_theta_from_diagonal(diag, calib)
        lo, hi = solved["theta_solved_interval_deg"]
        ok = lo - 0.01 <= true_theta <= hi + 0.01
        print(f"[selftest] true theta={true_theta} recovered interval={solved['theta_solved_interval_deg']} "
              f"-> {'PASS' if ok else 'FAIL'}")
        if not ok:
            raise SystemExit(1)
        theta_box = (lo, hi)
        diag_record = diag
        source = "selftest"
    else:
        diag = json.loads(Path(diag_path).read_text(encoding="utf-8"))
        solved = solve_theta_from_diagonal(diag, calib)
        theta_box = tuple(solved["theta_solved_interval_deg"])
        overlap = not (theta_box[1] < v1_theta[0] or theta_box[0] > v1_theta[1])
        print(f"[recheck] diagonal {diag.get('known_length_mm')} mm "
              f"vec {solved['diagonal_vector_px']} -> theta {theta_box} "
              f"(v1 range {v1_theta}, overlap={overlap})")
        diag_record = diag
        source = str(diag_path)

    gua = ra.envelope(points, sh_box, sv_box, theta_box, grid=(81, 81, 161))
    gua["limit_mm"] = limit
    gua["verdict"] = ("guaranteed_pass" if gua["L_hi_mm"] <= limit
                      else ("definite_exceed" if gua["L_lo_mm"] > limit
                            else "indeterminate"))
    gua["margin_to_limit_mm"] = round(limit - gua["L_hi_mm"], 4)

    mc_lo, mc_hi = gua["corner_chainage_lo_mm"], gua["corner_chainage_hi_mm"]
    m_values = sorted(set(
        [round(float(m), 3) for m in np.arange(0, math.floor(
            sum(ra.nominal_lengths(points, ra.APP_SCALE_MM_PER_PX, ra.APP_SCALE_MM_PER_PX, 90)) / 5) * 5 + 1, 5)]
        + [float(m) for m in range(int(math.floor(mc_lo)) - 1, int(math.ceil(mc_hi)) + 2)]))
    samples = ra.sample_calib_box(sh_box, sv_box, theta_box, n_sh=25, n_sv=25, n_th=61)
    stations = ra.station_loci(points, m_values, samples)
    amb = [r["station_mm"] for r in stations if r.get("assignment_flip")]

    # locatability summary for the handoff
    definite_image_points = [
        {"name": "P0 start", "pixel_xy": points[0], "basis": "archived route vertex, re-point directly"},
        {"name": "P1 corner", "pixel_xy": points[1], "basis": "archived route vertex, re-point directly"},
        {"name": "P2 end", "pixel_xy": points[2], "basis": "archived route vertex, re-point directly"},
    ]
    leg_fixed = [{"station_mm": r["station_mm"], "host_segments": r["host_segments"],
                  "max_along_leg_spread_px": max(
                      r.get("seg1_spread_px", 0) or 0, r.get("seg2_spread_px", 0) or 0)}
                 for r in stations if not r.get("assignment_flip") and r["station_mm"] % 5 == 0]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    record = {
        "schema": "gsb205-recheck-v2-selftest" if selftest else "gsb205-recheck-v2",
        "timestamp_utc": stamp,
        "source_diagonal": source,
        "diagonal_ruler": diag_record,
        "calibration_v1_ref": "records/calibration-v1.json (unchanged)",
        "route_ref": "records/route-p205-v1.json (frozen original line, unchanged)",
        "theta_used_deg": list(theta_box),
        "theta_solve": solved if not selftest else {"selftest": True, **solved},
        "scale_box_unchanged": {"s_H_mm_per_px": sh_box, "s_V_mm_per_px": sv_box},
        "limit_mm": limit,
        "guarantee": gua,
        "ambiguous_stations_mm": amb,
        "definite_image_points": definite_image_points,
        "grid_station_spreads": leg_fixed,
        "verdict": gua["verdict"],
        "note": ("Re-check of the SAME archived P-205 pixel line. v1 calibration and the original "
                "route record are retained for traceability; this record is the v2 successor."),
    }
    if selftest:
        st_dir = RECORDS / "selftest"
        st_dir.mkdir(exist_ok=True)
        out_path = st_dir / f"recheck-selftest-{stamp}.json"
        out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote SELF-TEST artifact", out_path.relative_to(ROOT))
        return record
    out_path = RECORDS / f"recheck-p205-{stamp}.json"
    out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    latest = RECORDS / "recheck-p205-latest.json"
    latest.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"L envelope [{gua['L_lo_mm']:.3f}, {gua['L_hi_mm']:.3f}] mm vs L*={limit} "
          f"-> {gua['verdict']} (margin {gua['margin_to_limit_mm']:.3f})")
    print(f"corner chainage band [{mc_lo:.3f}, {mc_hi:.3f}] mm")
    print(f"assignment-ambiguous mileage points: {amb}")
    print("definite image points: P0", points[0], "P1", points[1], "P2", points[2])
    print("wrote", out_path.relative_to(ROOT), "and recheck-p205-latest.json")
    return record


def main():
    ap = argparse.ArgumentParser(description="GSB-205-2 third-ruler re-check of frozen route P-205")
    ap.add_argument("diagonal", nargs="?", help="path to diagonal ruler JSON")
    ap.add_argument("--limit", type=float, default=None, help="work-order limit mm (default: route record)")
    ap.add_argument("--selftest", action="store_true", help="run solver self-test with synthetic diagonal")
    args = ap.parse_args()
    if not args.selftest and not args.diagonal:
        ap.error("provide a diagonal ruler JSON path or --selftest")
    run_recheck(Path(args.diagonal) if args.diagonal else None, args.limit, args.selftest)


if __name__ == "__main__":
    main()

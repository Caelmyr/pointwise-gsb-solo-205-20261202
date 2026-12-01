#!/usr/bin/env python3
"""Seed the GSB-205-2 handoff library in the SnowSection workbench.

Uses the application's own stack (demo frames, WorkspaceStore, operations
dispatch, reviews, exchange archive) so the two-ruler scale cross-check and
the P-205 kinked distance line are saved as first-class, fingerprinted findings
bound to the exact source capture. Writes workbench-bindings.json and a verified
Evidence ZIP into records/.
"""
from __future__ import annotations

import json
import shutil
import sys
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, "/workspace")

from snowsection.demo import TRAINING_LABEL, TRAINING_SOURCE, survey_frames  # noqa: E402
from snowsection.operations import compute  # noqa: E402
from snowsection.archive import create_exchange, public_check, verify_exchange  # noqa: E402
from snowsection.reviews import change_status  # noqa: E402
from snowsection.store import WorkspaceStore, hash_data  # noqa: E402

LIBRARY = ROOT / "library"
RECORDS = ROOT / "records"


def main():
    # Fresh, deterministic rebuild of the handoff library (this folder is ours).
    if LIBRARY.exists():
        shutil.rmtree(LIBRARY)
    LIBRARY.mkdir(parents=True)
    store = WorkspaceStore(str(LIBRARY))

    frames = survey_frames()
    ws = store.create_demo(
        TRAINING_SOURCE,
        "GSB-205-2 雪剖面双标尺标定与 P-205 转折巡查线交接档",
        "NS-01 cold-room block · same field of view · handoff 2026-12-01",
        frames,
    )
    captures = store.list_captures(ws["id"])
    cap0 = next(c for c in captures if c.measurement.name == "Before · transmitted")
    print("workspace", ws["id"])
    print("primary capture", cap0.id, cap0.measurement.name, cap0.frame_hash[:16],
          cap0.width, cap0.height)

    route = json.loads((RECORDS / "route-p205-v1.json").read_text(encoding="utf-8"))
    calib = json.loads((RECORDS / "calibration-v1.json").read_text(encoding="utf-8"))
    re = calib["ruler_evidence"]

    # ---- Finding 1: native Section scale cross-check with BOTH rulers in one
    #      result (same capture / same FOV), each with its measured endpoints.
    scale_params = {
        "min_coverage": 0.88,
        "relative_tolerance": 0.055,
        "references": [
            {
                "label": "V vertical measured mm ruler: (50,84) 0mm -> (50,420) 81mm",
                "points": re["vertical_ruler"]["endpoints_px"],
                "length_mm": re["vertical_ruler"]["reading_last_label_mm"],
            },
            {
                "label": "H horizontal measured 24 mm bar: (535,466) -> (635,466)",
                "points": re["horizontal_ruler"]["endpoints_px"],
                "length_mm": re["horizontal_ruler"]["certified_length_mm"],
            },
        ],
    }
    handles, options, report, arrays = compute(
        store, ws["id"], "scale", [cap0.id], scale_params)
    scale_result = store.create_result(
        ws["id"], "scale", handles, options, report, arrays)
    print("scale result", scale_result.id, "decision", report["decision"])

    # ---- Finding 2: the selected kinked ordinary measurement line P-205
    distance_params = {"points": route["points_px"], "spacing_mm": 1.0}
    handles2, options2, report2, arrays2 = compute(
        store, ws["id"], "distance", [cap0.id], distance_params)
    dist_result = store.create_result(
        ws["id"], "distance", handles2, options2, report2, arrays2)
    print("distance result", dist_result.id,
          "stats", report2["statistics"], "segments",
 [(s["segment"], s["length_mm"], s["support_fraction"]) for s in report2["segments"]])

    # ---- Review decisions recorded on the findings
    note_scale = ("GSB-205-2 交接：同一视野两条实测标尺（纵向 0-81mm、横向 24mm）"
                  "均由原图墨线复点得到；原生交叉核对两条 implied scale 与记录 0.24mm/px "
                  "一致。夹角范围与联合长度保证见 records/calibration-v1.json 与 "
                  "guarantee-p205-v1.json；第三条对角尺到位后按 recheck_third_ruler.py 重核。")
    note_route = ("GSB-205-2 选定原线 P-205（3 点 2 段，含一个拐点），两段探测器支持率均 1.0。"
                  "v1 联合标定包络全长 133.33-136.13mm，对 L*=140mm 保证合格（裕度 3.87mm）；"
                  "里程 55/56/57/58mm 在拐点两侧均可落点，已在 annotated/03 标出可能段。"
                  "原线坐标冻结于 route-p205-v1.json，第三尺后仍按此原线重核。")
    rv_scale = change_status(store, scale_result.id, {
        "status": "verified", "reviewer": "GSB-205 handoff shift", "note": note_scale})
    rv_dist = change_status(store, dist_result.id, {
        "status": "verified", "reviewer": "GSB-205 handoff shift", "note": note_route})
    print("reviews:", rv_scale["record"]["revision"], rv_dist["record"]["revision"])

    # ---- Official Exchange ZIP (findings + source capture planes) and verify
    zip_bytes = create_exchange(store, ws, [scale_result.id, dist_result.id], True)
    zip_path = RECORDS / "snowsection-exchange-GSB205-2.zip"
    zip_path.write_bytes(zip_bytes)
    bundle = verify_exchange(BytesIO(zip_bytes))
    check = public_check(bundle)
    print("exchange zip", zip_path.name, len(zip_bytes), "bytes verified:", check["verified"],
          "results", [r["title"] for r in check["results"]])

    bindings = {
        "schema": "gsb205-workbench-bindings-v1",
        "library_path": str(LIBRARY),
        "database": str(LIBRARY / "survey.sqlite3"),
        "web_launch": "SNOWSECTION_DATA=%s SNOWSECTION_BIND=127.0.0.1 SNOWSECTION_PORT=8428 "
                      "python3 -m snowsection.web  (from /workspace)" % LIBRARY,
        "workspace": {"id": ws["id"], "title": ws["title"], "source": TRAINING_SOURCE,
                      "created_at": ws["created_at"]},
        "primary_capture": {
            "id": cap0.id, "name": cap0.measurement.name,
            "frame_hash": cap0.frame_hash,
            "measurement_hash": cap0.binding()["measurement_hash"],
            "width": cap0.width, "height": cap0.height,
            "photo_sha256": route["photo_sha256"],
            "evidence_png": "evidence/ns01-frame0-Before__transmitted.png",
        },
        "findings": [
            {"role": "both-rulers-scale-crosscheck", "result_id": scale_result.id,
             "operation": "scale", "fingerprint": scale_result.fingerprint,
             "created_at": scale_result.created_at,
             "review_revision": rv_scale["record"]["revision"],
             "native_decision": report["decision"]},
            {"role": "selected-route-P205-distance", "result_id": dist_result.id,
             "operation": "distance", "fingerprint": dist_result.fingerprint,
             "created_at": dist_result.created_at,
             "review_revision": rv_dist["record"]["revision"],
             "native_statistics": report2["statistics"]},
        ],
        "exchange_zip": {"path": str(zip_path.relative_to(ROOT)), "sha256": hash_data(zip_bytes),
                         "bytes": len(zip_bytes), "verified": bool(check["verified"])},
        "package_records": {
            "calibration": "records/calibration-v1.json",
            "ruler_evidence": "records/ruler-evidence.json",
            "route": "records/route-p205-v1.json",
            "guarantee": "records/guarantee-p205-v1.json",
            "stations_csv": "records/stations-p205-v1.csv",
            "stations_json": "records/stations-p205-v1.json",
        },
    }
    (RECORDS / "workbench-bindings.json").write_text(
        json.dumps(bindings, ensure_ascii=False, indent=2), encoding="utf-8")
    print("bindings written:", RECORDS / "workbench-bindings.json")


if __name__ == "__main__":
    main()

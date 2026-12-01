"""End-to-end tests for the authorized dual-photo colour handover package."""

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snowsection.demo import TRAINING_LABEL, TRAINING_SOURCE, survey_frames
from snowsection.handover import (
    EXPECTED_FILES,
    REASON_AUTHORIZATION,
    REASON_NOT_CAPTURED,
    build_handover_package,
    independent_alignment_check,
    inspect_handover,
    issue_receipt,
    public_inspection,
    recompute_adopt,
    receipt_pdf_bytes,
    suggest_regions,
)
from snowsection.operations import compute
from snowsection.reviews import change_status
from snowsection.store import WorkspaceStore
from snowsection.web import create_app


POLYGON = [[100, 120], [614, 120], [614, 274], [100, 274]]
SHIFT_PARAMS = {"model": "translation", "shift_x": -4, "shift_y": 3,
               "minimum_delta": 8, "points": POLYGON}
GRANTS = [
    {"capture_role": "reference", "region": [90, 100, 620, 300],
     "grant_id": "AUTH-BEFORE-1", "granted_by": "PI Wang",
     "scope": "Local colour record handover"},
    {"capture_role": "moving", "region": [96, 96, 600, 280],
     "grant_id": "AUTH-AFTER-1", "granted_by": "PI Wang",
     "scope": "Local colour record handover"},
]


def handover_body(before_id, after_id, regions=None):
    grants = [
        dict(GRANTS[0], capture_id=before_id),
        dict(GRANTS[1], capture_id=after_id),
    ]
    if regions is not None:
        grants[0]["region"] = regions[0]
        grants[1]["region"] = regions[1]
    return {
        "issuer_lab": "NS-01 optics lab", "operator": "Lin",
        "recipient_lab": "North cryo lab", "grant_reference": "GRANT-TEST-01",
        "note": "Test authorized handover.",
        "authorizations": grants,
    }


class HandoverTestBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="snowsection-handover-test-")
        cls.data_root = os.path.join(cls.tmp, "data")
        cls.store = WorkspaceStore(cls.data_root)
        cls.workspace = cls.store.create_demo(
            TRAINING_SOURCE + "-handover-test", TRAINING_LABEL,
            "Authorized handover test survey", survey_frames(),
        )
        caps = cls.store.list_captures(cls.workspace["id"])
        cls.before = next(c for c in caps if c.measurement.name == "Before · transmitted")
        cls.after = next(c for c in caps if c.measurement.name == "After · transmitted")

        handles, options, report, arrays = compute(
            cls.store, cls.workspace["id"], "lab-pair",
            [cls.before.id, cls.after.id], SHIFT_PARAMS,
        )
        cls.result = cls.store.create_result(
            cls.workspace["id"], "lab-pair", handles, options, report, arrays,
        )
        change_status(cls.store, cls.result.id, {
            "status": "verified", "revision": 0, "reviewer": "LH",
            "note": "Original alignment reviewed.",
        })
        cls.body = handover_body(cls.before.id, cls.after.id)
        cls.zip_bytes = build_handover_package(cls.store, cls.result.id, cls.body)
        cls.package = inspect_handover(cls.zip_bytes)

        marker_params = {
            "model": "translation", "marker_tolerance_px": 2.0, "minimum_delta": 8,
            "points": POLYGON,
            "markers": [
                {"reference": [200, 180], "secondary": [204, 177]},
                {"reference": [400, 200], "secondary": [404, 197]},
                {"reference": [500, 240], "secondary": [504, 237]},
            ],
        }
        handles2, options2, report2, arrays2 = compute(
            cls.store, cls.workspace["id"], "lab-pair",
            [cls.before.id, cls.after.id], marker_params,
        )
        cls.marker_result = cls.store.create_result(
            cls.workspace["id"], "lab-pair", handles2, options2, report2, arrays2,
        )

        cls.app = create_app(cls.data_root)
        cls.client = cls.app.test_client()

    def test_01_package_has_exact_member_set_and_no_full_planes(self):
        import zipfile
        with zipfile.ZipFile(io.BytesIO(self.zip_bytes)) as archive:
            names = set(archive.namelist())
        self.assertEqual(names, EXPECTED_FILES)
        self.assertFalse(any(name.endswith(".npz") for name in names))
        inspection = public_inspection(self.package)
        self.assertTrue(inspection["verified"])
        self.assertEqual(len(inspection["checks"]), len(EXPECTED_FILES) - 1)

    def test_02_two_edge_causes_are_separately_recorded(self):
        scope = self.package.sheet["scope"]
        counts = scope["primary_category_counts"]
        self.assertGreater(counts[REASON_AUTHORIZATION], 0, "expected authorization-edge pixels")
        self.assertGreater(counts[REASON_NOT_CAPTURED], 0, "expected not-captured edge pixels")
        self.assertNotEqual(
            scope["blocked_authorization_scope_pixels"],
            scope["blocked_source_not_captured_pixels"],
        )
        catalog = scope["reason_catalog"]
        self.assertIn("授权范围不够", catalog[REASON_AUTHORIZATION]["label_zh"])
        self.assertIn("原照没拍实", catalog[REASON_NOT_CAPTURED]["label_zh"])
        categories = {row["category"] for row in self.package.edge_rows}
        self.assertIn(REASON_AUTHORIZATION, categories)
        self.assertIn(REASON_NOT_CAPTURED, categories)

    def test_03_crops_are_exact_authorized_slices_and_hashes_bind(self):
        handles = self.store.verify_result_sources(self.result)
        frames = [self.store.load_frame(handle) for handle in handles]
        auths = {a["role"]: a for a in self.package.sheet["authorizations"]}
        for role, frame, decoded in (
            ("reference", frames[0], self.package.ref),
            ("moving", frames[1], self.package.mov),
        ):
            left, top, right, bottom = auths[role]["region"]
            np.testing.assert_array_equal(
                decoded.rgb, frame.rgb[top:bottom, left:right],
            )
            np.testing.assert_array_equal(
                decoded.valid, frame.valid[top:bottom, left:right],
            )
            self.assertEqual(decoded.rgb.shape[:2], (bottom - top, right - left))

    def test_04_identity_alignment_and_scope_traceable(self):
        sheet = self.package.sheet
        identity = sheet["identity"]
        self.assertEqual(identity["result_id"], self.result.id)
        self.assertEqual(identity["result_fingerprint"], self.result.fingerprint)
        self.assertEqual(identity["operation"], "lab-pair")
        self.assertEqual(sheet["alignment"]["matrix"][0][2], -4.0)
        self.assertEqual(sheet["alignment"]["matrix"][1][2], 3.0)
        self.assertEqual(sheet["alignment"]["review_status"], "verified")
        self.assertEqual(sheet["alignment"]["reviewer"], "LH")
        self.assertIn("original coordinates", sheet["coordinate_convention"])
        self.assertGreater(sheet["scope"]["recomputable_pixels"], 1000)
        self.assertTrue(sheet["review_qualification"]["single_authoritative_sheet"])
        statements = " ".join(sheet["review_qualification"]["statements"])
        self.assertIn("not a review of the complete original photographs", statements)

    def test_05_adopt_recompute_matches_shipped_summary(self):
        adopt = recompute_adopt(self.package)
        self.assertTrue(adopt["consistency"]["matches_shipped_summary"])
        self.assertEqual(
            adopt["statistics"]["common_measured_pixels"],
            self.package.summary["statistics"]["common_measured_pixels"],
        )
        self.assertGreater(adopt["row_count"], 1000)
        self.assertEqual(len(adopt["sample_rows"]), min(120, adopt["row_count"]))
        csv_bytes = recompute_adopt(self.package, make_csv=True)["csv"]
        self.assertTrue(csv_bytes.startswith(b"\xef\xbb\xbfcolumn_original"))

    def test_06_shift_only_record_blocks_independent_markers(self):
        check = independent_alignment_check(self.package)
        self.assertFalse(check["available"])
        self.assertEqual(check["reason_code"], "no_registration_markers_in_record")
        caps = self.package.capabilities
        self.assertTrue(caps["adopt_verified_alignment_recompute"]["available"])
        self.assertTrue(caps["receipt"]["available"])

    def test_07_marker_record_all_inside_grants_allows_independent_check(self):
        body = handover_body(self.before.id, self.after.id)
        zip_bytes = build_handover_package(self.store, self.marker_result.id, body)
        package = inspect_handover(zip_bytes)
        check = independent_alignment_check(package)
        self.assertTrue(check["available"], check)
        self.assertTrue(check["agrees_with_carried"], check)
        self.assertEqual(check["rms_px"], 0.0)
        self.assertEqual(check["translation_delta_px"], 0.0)

    def test_08_marker_record_clipped_grant_blocks_and_receipt_works(self):
        regions = ([90, 100, 620, 300], [96, 96, 300, 280])
        body = handover_body(self.before.id, self.after.id, regions=regions)
        zip_bytes = build_handover_package(self.store, self.marker_result.id, body)
        package = inspect_handover(zip_bytes)
        check = independent_alignment_check(package)
        self.assertFalse(check["available"])
        self.assertEqual(check["reason_code"], "alignment_marker_images_outside_authorization")
        self.assertGreaterEqual(check["missing_count"], 2)
        receipt = issue_receipt(package, "North cryo lab", "awaiting marker images", "Dr Zhao")
        self.assertEqual(receipt["kind"], "snowsection-handover-receipt-v1")
        self.assertEqual(receipt["package_sha256"], package.digest)
        self.assertTrue(receipt["integrity"]["single_sheet"])
        self.assertTrue(receipt["integrity"]["pixel_audit"])
        pdf = receipt_pdf_bytes(receipt)
        self.assertTrue(pdf.startswith(b"%PDF-"))

    def test_09_tampered_package_rejected(self):
        bad = bytearray(self.zip_bytes)
        bad[len(bad) // 2] ^= 0xFF
        with self.assertRaises(Exception):
            inspect_handover(bytes(bad))

    def test_10_http_flow(self):
        # Suggest endpoint
        resp = self.client.get(f"/api/results/{self.result.id}/handover/suggest")
        self.assertEqual(resp.status_code, 200, resp.data)
        suggestion = resp.get_json()
        self.assertEqual(len(suggestion["captures"]), 2)
        self.assertEqual(suggestion["captures"][0]["role"], "reference")

        # Plan endpoint
        resp = self.client.post(
            f"/api/results/{self.result.id}/handover/plan",
            json=self.body,
        )
        self.assertEqual(resp.status_code, 200, resp.data)
        self.assertEqual(resp.get_json()["sheet"]["kind"], "snowsection-handover-sheet-v1")

        # Build endpoint returns a ZIP download
        resp = self.client.post(
            f"/api/results/{self.result.id}/handover/build", json=self.body,
        )
        self.assertEqual(resp.status_code, 200, resp.data)
        self.assertTrue(resp.data.startswith(b"PK"))
        self.assertIn("zip", resp.mimetype)

        upload = {"bundle": (io.BytesIO(self.zip_bytes), "handover.zip")}
        resp = self.client.post("/api/handover/inspect", data=upload,
                                content_type="multipart/form-data")
        self.assertEqual(resp.status_code, 200, resp.data)
        inspection = resp.get_json()
        self.assertTrue(inspection["verified"])

        resp = self.client.post(
            "/api/handover/recompute",
            data={"bundle": (io.BytesIO(self.zip_bytes), "h.zip"), "mode": "adopt"},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200, resp.data)
        self.assertGreater(resp.get_json()["row_count"], 1000)

        resp = self.client.post(
            "/api/handover/recompute",
            data={"bundle": (io.BytesIO(self.zip_bytes), "h.zip"),
                  "mode": "adopt", "format": "csv"},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200, resp.data)
        self.assertIn("column_original", resp.data.decode("utf-8-sig").splitlines()[0])

        resp = self.client.post(
            "/api/handover/recompute",
            data={"bundle": (io.BytesIO(self.zip_bytes), "h.zip"), "mode": "independent"},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200, resp.data)
        self.assertFalse(resp.get_json()["available"])

        resp = self.client.post(
            "/api/handover/preview",
            data={"bundle": (io.BytesIO(self.zip_bytes), "h.zip")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200, resp.data)
        self.assertTrue(resp.data.startswith(b"\x89PNG"))

        resp = self.client.post(
            "/api/handover/sheet-pdf",
            data={"bundle": (io.BytesIO(self.zip_bytes), "h.zip")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200, resp.data)
        self.assertTrue(resp.data.startswith(b"%PDF-"))

        resp = self.client.post(
            "/api/handover/receipt",
            data={"bundle": (io.BytesIO(self.zip_bytes), "h.zip"),
                  "recipient_lab": "North cryo lab", "note": "received"},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 201, resp.data)
        receipt = resp.get_json()
        self.assertEqual(receipt["recipient_lab"], "North cryo lab")

        resp = self.client.post(
            "/api/handover/receipt",
            data={"bundle": (io.BytesIO(self.zip_bytes), "h.zip"),
                  "recipient_lab": "North cryo lab", "format": "pdf"},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200, resp.data)
        self.assertTrue(resp.data.startswith(b"%PDF-"))

    def test_11_http_rejects_non_zip(self):
        resp = self.client.post(
            "/api/handover/inspect",
            data={"bundle": (io.BytesIO(b"not a zip at all"), "x.zip")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)

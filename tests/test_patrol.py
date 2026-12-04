"""Round-trip patrol planner and job-workflow checks. Runs under unittest or pytest."""

from io import BytesIO
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from snowsection import patrol
from snowsection.frame import Frame, Scene
from snowsection.spatial import distance_to_invalid
from snowsection.values import InputError
from snowsection.web import create_app


MM = 0.5
START_ZONE = [[1, 4], [5, 4], [5, 44], [1, 44]]
END_ZONE = [[64, 4], [68, 4], [68, 44], [64, 44]]


def make_frame(valid, mm=MM, seed=5):
    valid = np.asarray(valid, dtype=bool)
    rng = np.random.default_rng(seed)
    rgb = (rng.random((*valid.shape, 3)) * 255).astype(np.uint8)
    scene = Scene.read({"name": "patrol-test", "mm_per_pixel": mm})
    return Frame(rgb, valid, scene)


def base_params(**extra):
    params = {
        "start_zone": START_ZONE,
        "end_zone": END_ZONE,
        "clearance_out_mm": 0.5,
        "clearance_ret_mm": 0.5,
        "photo_range_mm": 1.0,
        "strategy": "early_arrival",
    }
    return params | extra


def two_corridors():
    valid = np.zeros((48, 70), bool)
    valid[8:14, 2:68] = True
    valid[30:36, 2:68] = True
    return valid


class PlannerTest(unittest.TestCase):
    def test_disjoint_seed_vertex_disjoint(self):
        valid = np.zeros((2, 6), bool)
        valid[:] = True
        weights = np.ones(valid.shape)
        sources = np.zeros_like(valid)
        sources[:, 0] = True
        targets = np.zeros_like(valid)
        targets[:, -1] = True
        pair = patrol._disjoint_pair(valid, weights, sources, targets)
        self.assertIsNotNone(pair)
        first, second = pair
        self.assertEqual(len(first), 6)
        self.assertEqual(len(second), 6)
        self.assertFalse(set(first) & set(second))
        self.assertEqual({y for y, _ in first} | {y for y, _ in second}, {0, 1})

    def test_disjoint_seed_impossible(self):
        valid = np.zeros((1, 6), bool)
        valid[:] = True
        weights = np.ones(valid.shape)
        sources = np.zeros_like(valid)
        sources[:, 0] = True
        targets = np.zeros_like(valid)
        targets[:, -1] = True
        self.assertIsNone(patrol._disjoint_pair(valid, weights, sources, targets))

    def test_paired_plan_uses_separated_tracks(self):
        frame = make_frame(two_corridors())
        report, arrays = patrol.plan_roundtrip(frame, base_params(photo_range_mm=1.0))
        dock = arrays["docks"]
        self.assertFalse(np.any(arrays["outbound"] & arrays["homeward"] & ~dock))
        self.assertGreater(report["statistics"]["separation_mm"], 1.0)
        self.assertTrue(report["statistics"]["paired"])
        self.assertEqual(report["statistics"]["outbound_length_mm"],
                         report["statistics"]["return_length_mm"])

    def test_starved_corridor_is_rejected(self):
        valid = np.zeros((48, 70), bool)
        valid[14:17, 2:68] = True
        frame = make_frame(valid)
        with self.assertRaises(InputError):
            patrol.plan_roundtrip(frame, base_params(photo_range_mm=1.0))

    def test_narrow_corridor_pairs_when_range_allows(self):
        valid = np.zeros((48, 70), bool)
        valid[14:17, 2:68] = True
        frame = make_frame(valid)
        report, arrays = patrol.plan_roundtrip(frame, base_params(photo_range_mm=0.5))
        self.assertFalse(np.any(arrays["outbound"] & arrays["homeward"] & ~arrays["docks"]))

    def test_strategy_moves_wide_corridor_to_loaded_return(self):
        valid = np.zeros((48, 70), bool)
        valid[6:12, 2:68] = True
        valid[30:32, 2:68] = True
        valid[30:32, 30:40] = False
        valid[32:34, 29:41] = True
        frame = make_frame(valid)
        margin = distance_to_invalid(valid, MM)
        params = base_params(photo_range_mm=2.5)
        clearance = {}
        for strategy in ("early_arrival", "loaded_return"):
            report, arrays = patrol.plan_roundtrip(frame, params | {"strategy": strategy})
            dock = arrays["docks"]
            clearance[strategy] = (
                margin[arrays["outbound"] & ~dock].min(),
                margin[arrays["homeward"] & ~dock].min(),
            )
        early_out, early_ret = clearance["early_arrival"]
        loaded_out, loaded_ret = clearance["loaded_return"]
        self.assertGreater(early_out, early_ret)
        self.assertGreater(loaded_ret, loaded_out)

    def test_overlapping_docks_rejected(self):
        frame = make_frame(two_corridors())
        params = base_params(end_zone=[[2, 6], [8, 6], [8, 30], [2, 30]])
        with self.assertRaises(InputError):
            patrol.plan_roundtrip(frame, params)

    def test_rasterize_and_footprint(self):
        mask = patrol.rasterize_line((10, 10), np.array([[1.0, 1.0], [8.0, 8.0]]))
        self.assertTrue(mask[1, 1] and mask[8, 8] and mask[4, 4])
        single = np.zeros((9, 9), bool)
        single[4, 4] = True
        self.assertEqual(int(patrol.footprint_of(single, 0).sum()), 1)
        self.assertEqual(int(patrol.footprint_of(single, 1).sum()), 5)


def png_upload(valid, seed=5):
    frame = make_frame(valid, seed=seed)
    photo = BytesIO()
    Image.fromarray(frame.rgb).save(photo, "PNG")
    mask = BytesIO()
    Image.fromarray(valid.astype(np.uint8) * 255).save(mask, "PNG")
    return photo.getvalue(), mask.getvalue()


class WorkflowTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.app = create_app(self.tmp.name)
        self.client = self.app.test_client()
        survey = self.client.post("/api/workspaces", json={"title": "Cold room"}).get_json()
        self.survey_id = survey["id"]

    def tearDown(self):
        self.tmp.cleanup()

    def upload(self, valid, seed=5):
        photo, mask = png_upload(valid, seed)
        response = self.client.post(
            f"/api/workspaces/{self.survey_id}/captures",
            data={"photo": (BytesIO(photo), "photo.png"), "support": (BytesIO(mask), "mask.png"),
                  "name": "corridor", "mm_per_pixel": str(MM)},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 201, response.get_json())
        return response.get_json()["id"]

    def create_job(self, capture_id, **overrides):
        response = self.client.post(
            f"/api/workspaces/{self.survey_id}/patrols",
            json={"capture_id": capture_id, "params": base_params(**overrides)},
        )
        self.assertEqual(response.status_code, 201, response.get_json())
        return response.get_json()

    def test_roundtrip_job_lifecycle(self):
        valid = np.zeros((48, 70), bool)
        valid[6:12, 2:68] = True
        valid[20:26, 2:68] = True
        valid[34:40, 2:68] = True
        capture_id = self.upload(valid)

        job = self.create_job(capture_id, photo_range_mm=2.5)
        self.assertEqual(job["status"], "planned")
        self.assertEqual(job["revision"], 1)
        plan = job["plan"]
        self.assertTrue(plan["statistics"]["paired"])
        self.assertGreater(plan["statistics"]["separation_mm"], 2.5)
        self.assertEqual(len(job["events"]), 1)
        self.assertEqual(job["events"][0]["kind"], "planned")

        listed = self.client.get(f"/api/workspaces/{self.survey_id}/patrols").get_json()
        self.assertEqual(len(listed["patrols"]), 1)

        # Confirm the walked outbound line (the dispatched track), with a stale revision first.
        walked_line = plan["outbound"]["geometry"]
        stale = self.client.post(f"/api/patrols/{job['id']}/outbound",
                                 json={"line": walked_line, "revision": 9})
        self.assertEqual(stale.status_code, 409)
        confirmed = self.client.post(f"/api/patrols/{job['id']}/outbound",
                                     json={"line": walked_line, "revision": 1})
        self.assertEqual(confirmed.status_code, 201, confirmed.get_json())
        confirmed = confirmed.get_json()
        self.assertEqual(confirmed["status"], "outbound_confirmed")
        self.assertEqual(confirmed["revision"], 2)
        self.assertTrue(confirmed["has_footprint"])
        self.assertEqual(confirmed["walked"]["deviation_from_plan"]["max_mm"], 0.0)
        footprint_pixels = confirmed["walked"]["footprint"]["pixels"]
        self.assertGreater(footprint_pixels, confirmed["walked"]["pixels"])

        again = self.client.post(f"/api/patrols/{job['id']}/outbound",
                                 json={"line": walked_line, "revision": 2})
        self.assertEqual(again.status_code, 400)

        # Return evaluation on the same support: the planned return still works.
        decision = self.client.post(f"/api/patrols/{job['id']}/return-check",
                                    json={"capture_id": capture_id, "revision": 2})
        self.assertEqual(decision.status_code, 201, decision.get_json())
        decision = decision.get_json()
        self.assertEqual(decision["decision"]["decision"], "as_planned")
        self.assertEqual(decision["status"], "return_ready")

        # Identify which corridor each direction uses.
        centers = (9, 23, 37)

        def corridor_of(geometry):
            row = float(np.median([y for _, y in geometry]))
            return min(centers, key=lambda centre: abs(centre - row))

        out_center = corridor_of(plan["outbound"]["geometry"])
        ret_center = corridor_of(plan["return"]["geometry"])
        self.assertNotEqual(out_center, ret_center)

        def block_corridor(support, centre):
            support[centre - 3:centre + 3, 30:40] = False

        # A new photograph that blocks the planned return corridor forces a reroute.
        blocked = valid.copy()
        block_corridor(blocked, ret_center)
        capture2 = self.upload(blocked, seed=6)
        decision = self.client.post(f"/api/patrols/{job['id']}/return-check",
                                    json={"capture_id": capture2, "revision": 3})
        self.assertEqual(decision.status_code, 201, decision.get_json())
        decision = decision.get_json()
        self.assertEqual(decision["decision"]["decision"], "rerouted")
        self.assertGreater(decision["decision"]["planned_return_check"]["blocked_pixels"], 0)
        self.assertIsNotNone(decision["decision"]["return_track"])

        # Blocking every corridor outside the photographed swath leaves nothing: wait for a retake.
        strangled = valid.copy()
        for centre in centers:
            if centre != out_center:
                block_corridor(strangled, centre)
        capture3 = self.upload(strangled, seed=7)
        decision = self.client.post(f"/api/patrols/{job['id']}/return-check",
                                    json={"capture_id": capture3, "revision": 4})
        self.assertEqual(decision.status_code, 201, decision.get_json())
        decision = decision.get_json()
        self.assertEqual(decision["decision"]["decision"], "awaiting_retake")
        self.assertEqual(decision["status"], "awaiting_retake")
        self.assertIsNone(decision["decision"]["return_track"])

        # A later re-photograph reopens the corridor; the job recovers and keeps its history.
        capture4 = self.upload(valid, seed=8)
        decision = self.client.post(f"/api/patrols/{job['id']}/return-check",
                                    json={"capture_id": capture4, "revision": 5})
        self.assertEqual(decision.status_code, 201, decision.get_json())
        decision = decision.get_json()
        self.assertEqual(decision["decision"]["decision"], "as_planned")
        kinds = [event["kind"] for event in decision["events"]]
        self.assertEqual(kinds, ["planned", "outbound_confirmed",
                                 "return_evaluated", "return_evaluated", "return_evaluated", "return_evaluated"])
        # The photographed footprint recorded at confirmation is unchanged by new photographs.
        footprints = [event["payload"]["decision"]["photographed_footprint"]["pixels"]
                      for event in decision["events"] if event["kind"] == "return_evaluated"]
        self.assertTrue(all(count == footprint_pixels for count in footprints))
        self.assertEqual(decision["walked"]["footprint"]["pixels"], footprint_pixels)

        # Evidence views render the planned pair and the confirmed footprint.
        for layer in ("outbound", "homeward", "footprint", "docks", "walked", "photo_footprint"):
            view = self.client.get(f"/api/patrols/{job['id']}/view.png?layer={layer}")
            self.assertEqual(view.status_code, 200, layer)
            self.assertEqual(view.mimetype, "image/png")

    def test_return_check_requires_confirmation(self):
        capture_id = self.upload(two_corridors())
        job = self.create_job(capture_id)
        response = self.client.post(f"/api/patrols/{job['id']}/return-check",
                                    json={"capture_id": capture_id, "revision": 1})
        self.assertEqual(response.status_code, 400)

    def test_walked_line_must_dock(self):
        capture_id = self.upload(two_corridors())
        job = self.create_job(capture_id)
        line = [[10.0, 10.0], [66.0, 11.0]]
        response = self.client.post(f"/api/patrols/{job['id']}/outbound",
                                    json={"line": line, "revision": 1})
        self.assertEqual(response.status_code, 400)

    def test_return_photo_must_share_grid(self):
        capture_id = self.upload(two_corridors())
        job = self.create_job(capture_id)
        walked_line = job["plan"]["outbound"]["geometry"]
        confirmed = self.client.post(f"/api/patrols/{job['id']}/outbound",
                                     json={"line": walked_line, "revision": 1})
        self.assertEqual(confirmed.status_code, 201, confirmed.get_json())
        other = np.zeros((30, 50), bool)
        other[10:16, 2:48] = True
        other[20:26, 2:48] = True
        capture2 = self.upload(other, seed=9)
        response = self.client.post(f"/api/patrols/{job['id']}/return-check",
                                    json={"capture_id": capture2, "revision": 2})
        self.assertEqual(response.status_code, 400)

    def test_infeasible_pair_creates_no_job(self):
        valid = np.zeros((48, 70), bool)
        valid[14:17, 2:68] = True
        capture_id = self.upload(valid)
        response = self.client.post(
            f"/api/workspaces/{self.survey_id}/patrols",
            json={"capture_id": capture_id, "params": base_params(photo_range_mm=1.0)},
        )
        self.assertEqual(response.status_code, 400)
        listed = self.client.get(f"/api/workspaces/{self.survey_id}/patrols").get_json()
        self.assertEqual(listed["patrols"], [])

    def test_measure_operation_and_reproduce(self):
        capture_id = self.upload(two_corridors())
        response = self.client.post(
            f"/api/workspaces/{self.survey_id}/measure",
            json={"operation": "patrol-pair", "captures": [capture_id],
                  "params": base_params(), "save": True},
        )
        self.assertEqual(response.status_code, 201, response.get_json())
        result_id = response.get_json()["id"]
        replay = self.client.post(f"/api/results/{result_id}/reproduce").get_json()
        self.assertTrue(replay["match"])


if __name__ == "__main__":
    unittest.main()

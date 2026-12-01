"""Authorized handover packages for one dual-photo colour-difference record.

A handover package carries, for each of the two source photographs, exactly one
declared export-authorized original-image region.  Every pixel-bearing member
(cropped original photo, cropped detector support, result preview) is confined
to those regions and is hash-bound to the single handover sheet.

The original record's registration matrix and zero-based original detector
coordinates are carried verbatim, so a receiver can recover readings that lie
inside the evidenced overlap.  Edge readings that would need interpolation taps
outside the *authorized crop* are split into two separately recorded causes:

* ``authorization_scope_insufficient`` (授权范围不够): the pixels exist in the
  original photograph and have detector support, but they are outside the
  region the owner authorized for export;
* ``source_not_captured`` (原照没拍实): the original photograph itself has no
  valid detector pixel there (mask hole, uncovered strip or outside frame).

The receiver can either adopt the carried (previously checked) alignment and
recompute only the evidenced local Lab differences, or refit the registration
from the shared marker images.  When the marker pixels are not inside the
authorized regions the honest outcome is a receipt plus a request for
shareable alignment images -- never a claim that the whole original photos
were reviewed.
"""

from collections import Counter
from dataclasses import dataclass, field
from io import BytesIO, StringIO
import csv
import json
from types import SimpleNamespace
from uuid import uuid4
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, UnidentifiedImageError
from scipy.ndimage import map_coordinates

from .colour import rgb_lab
from .handover_sheet import render_handover_preview, render_receipt_pdf, render_sheet_pdf
from .archive import _json as load_json_doc
from .registration import fit_registration
from .spatial import apply_transform, polygon_mask, read_polygon
from .store import hash_data, json_text
from .values import InputError, mapping, now_iso, record_id, rounded, sequence, text_value, value_range


SCHEMA = "snowsection-authorized-handover-v1"
SHEET_KIND = "snowsection-handover-sheet-v1"
MANIFEST_DOCUMENT = "snowsection-authorized-handover-manifest-v1"
RECEIPT_KIND = "snowsection-handover-receipt-v1"

REASON_RECOMPUTABLE = "recomputable"
REASON_AUTHORIZATION = "authorization_scope_insufficient"
REASON_NOT_CAPTURED = "source_not_captured"
REASON_BOTH = "both"

REASON_CATALOG = {
    REASON_AUTHORIZATION: {
        "code": REASON_AUTHORIZATION,
        "label_zh": "授权范围不够",
        "label_en": "Authorization scope insufficient",
        "meaning_zh": "边缘读数的插值/采样需要借用另一张原图授权裁边之外的像素；这些像素在原照中真实存在且有探测器支持，但不在本次允许外传的区域内。",
        "meaning_en": "The edge reading needs pixels beyond the other photo's authorized crop; the original photo did capture them, but export authorization does not cover them.",
    },
    REASON_NOT_CAPTURED: {
        "code": REASON_NOT_CAPTURED,
        "label_zh": "原照没拍实",
        "label_en": "Original photo not actually captured",
        "meaning_zh": "所需位置在另一张原照中没有有效探测器像素（支持掩膜空洞、未覆盖条带或画面之外），属于拍摄证据缺失，与授权范围无关。",
        "meaning_en": "The required position has no valid detector pixel in the original photo (mask hole, uncovered strip or outside the frame); a capture-evidence gap, not an authorization limit.",
    },
    REASON_BOTH: {
        "code": REASON_BOTH,
        "label_zh": "授权范围不够且原照没拍实",
        "label_en": "Both authorization and capture limits",
        "meaning_zh": "同一边缘读数同时遇到授权裁边外的有效像素需求和原照无支持像素，两类限制分别计数。",
        "meaning_en": "The same edge reading encounters both an out-of-authorization tap and an uncaptured tap; the two causes are counted independently.",
    },
}

COORDINATE_CONVENTION = (
    "Coordinates are zero-based pixel centres in the decoded original detector plane, "
    "exactly as in the source record.  A cropped member pixel at local (u,v) is original "
    "(origin_x+u, origin_y+v).  The carried 3x3 matrix maps the second (moving) original "
    "coordinates into the first (reference) original grid; recomputation inverts it for "
    "backward sampling and never re-centres the crop."
)

RECEIPT_STATEMENT = (
    "This receipt acknowledges delivery and checksum/pixel-audit verification of the named "
    "authorized handover package only.  It is not an independent verification of the carried "
    "registration and it is not a review of the complete original photographs or of the whole "
    "original finding.  Receiving the old record's statistics or partial local readings does "
    "not constitute review of the full original record."
)
RECEIPT_NEXT_STEP = (
    "To complete independent alignment review, request the shareable alignment-point images "
    "(authorized crops that contain every recorded marker pair, or a separately authorized "
    "registration image set).  Until then the recipient may adopt the explicitly carried "
    "previously checked alignment and recompute only the evidenced local colour differences."
)

OUTPUT_MAX = 60 * 1024**2
FILE_MAX = 44 * 1024**2
TOTAL_MAX = 95 * 1024**2
MEMBER_MAX = 64
MIN_READING_PIXELS = 5
MAX_EDGE_SAMPLES = 12

MANIFEST_PATH = "manifest.json"
SHEET_PATH = "handover.json"
SHEET_PDF_PATH = "sheet/handover-sheet.pdf"
REF_PHOTO_PATH = "images/reference-photo.png"
REF_SUPPORT_PATH = "images/reference-support.png"
MOV_PHOTO_PATH = "images/moving-photo.png"
MOV_SUPPORT_PATH = "images/moving-support.png"
PREVIEW_PATH = "preview/colour-diff-preview.png"
READINGS_PATH = "readings/local-colour-readings.csv"
SUMMARY_PATH = "readings/summary.json"
EDGE_LEDGER_PATH = "scope/edge-ledger.csv"

EXPECTED_FILES = frozenset({
    MANIFEST_PATH, SHEET_PATH, SHEET_PDF_PATH,
    REF_PHOTO_PATH, REF_SUPPORT_PATH, MOV_PHOTO_PATH, MOV_SUPPORT_PATH,
    PREVIEW_PATH, READINGS_PATH, SUMMARY_PATH, EDGE_LEDGER_PATH,
})
PIXEL_MEMBERS = {
    "reference": (REF_PHOTO_PATH, REF_SUPPORT_PATH),
    "moving": (MOV_PHOTO_PATH, MOV_SUPPORT_PATH),
}
PAIR_COLOUR_OPERATIONS = ("lab-pair", "settling-compare")


# ---------------------------------------------------------------------------
# Request validation and regions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GrantSpec:
    capture_id: str | None
    region: tuple[int, int, int, int]
    grant_id: str
    granted_by: str
    scope: str


@dataclass(frozen=True)
class HandoverRequest:
    issuer_lab: str
    operator: str
    recipient_lab: str
    grant_reference: str
    note: str
    grants: tuple[GrantSpec, ...]

    @classmethod
    def read(cls, data):
        data = mapping(data, "Handover request")
        issuer = text_value(data.get("issuer_lab", ""), "Issuing laboratory", 120, required=False) \
            or "SnowSection issuing laboratory"
        operator = text_value(data.get("operator", ""), "Operator initials or name", 60, required=False)
        recipient = text_value(data.get("recipient_lab", ""), "Recipient laboratory", 120, required=False)
        reference = text_value(data.get("grant_reference", ""), "Grant or handover reference", 100,
                               required=False)
        note = text_value(data.get("note", ""), "Handover note", 600, required=False)
        raw_grants = sequence(data.get("authorizations"), "Authorization regions", 2, 2)
        grants = []
        for index, item in enumerate(raw_grants):
            entry = mapping(item, f"Authorization {index + 1}")
            region = parse_region_coords(entry.get("region"), f"Authorization {index + 1} region")
            capture_id = entry.get("capture_id")
            if capture_id is not None:
                capture_id = record_id(capture_id, "Authorization capture")
            grant_id = text_value(entry.get("grant_id", ""), "Grant identifier", 80, required=False) \
                or f"AUTH-{uuid4().hex[:10]}"
            granted_by = text_value(entry.get("granted_by", ""), "Granted by", 80, required=False) \
                or operator or issuer
            scope_text = text_value(
                entry.get("scope", ""), "Authorization scope", 400, required=False,
            ) or "External transmission limited to the declared original-image region and its derived preview/readings."
            grants.append(GrantSpec(capture_id, region, grant_id, granted_by, scope_text))
        return cls(issuer, operator, recipient, reference, note, tuple(grants))


def parse_region_coords(value, label):
    coords = sequence(value, label, 4, 4)
    numbers = []
    for axis, raw in enumerate(coords):
        numbers.append(value_range(raw, f"{label} coordinate {axis + 1}", 0, 1024))
    left, top, right, bottom = [int(n) if float(n).is_integer() else None for n in numbers]
    if any(v is None for v in (left, top, right, bottom)):
        raise InputError(f"{label} must use whole pixel coordinates.")
    if not (0 <= left < right <= 1024 and 0 <= top < bottom <= 1024):
        raise InputError(f"{label} must be left<right and top<bottom within the detector grid.")
    return left, top, right, bottom


def check_region(region, shape, label):
    left, top, right, bottom = region
    height, width = shape
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise InputError(
            f"{label} [{left},{top},{right},{bottom}] lies outside the {width}×{height} original grid."
        )
    if right - left < 2 or bottom - top < 2:
        raise InputError(f"{label} must cover at least a 2×2 pixel area.")
    return region


def _assign_grants(grants, handles):
    by_capture = {handle.id: index for index, handle in enumerate(handles)}
    ordered: list[GrantSpec | None] = [None, None]
    implicit = []
    for grant in grants:
        if grant.capture_id is None:
            implicit.append(grant)
            continue
        if grant.capture_id not in by_capture:
            raise InputError("An authorization refers to a photograph that is not one of this colour record's two sources.")
        slot = by_capture[grant.capture_id]
        if ordered[slot] is not None:
            raise InputError("Each of the two photographs may carry exactly one authorization region.")
        ordered[slot] = grant
    for slot in range(2):
        if ordered[slot] is None:
            if not implicit:
                raise InputError("Provide exactly one authorization region for each of the two photographs.")
            ordered[slot] = implicit.pop(0)
    if implicit:
        raise InputError("Each photograph may carry exactly one authorization region.")
    return ordered  # type: ignore[return-value]


def _matrix(value):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise InputError("The original record does not carry a usable 3×3 registration matrix.")
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise InputError("The carried registration matrix is not finite and 3×3.")
    return matrix


def _translation(tx, ty):
    return np.array([[1.0, 0.0, float(tx)], [0.0, 1.0, float(ty)], [0.0, 0.0, 1.0]])


# ---------------------------------------------------------------------------
# Coordinate-preserving cropped colour-difference recomputation
# ---------------------------------------------------------------------------

def crop_colour_diff(ref_rgb, ref_valid, ref_origin, mov_rgb, mov_valid, mov_origin,
                     matrix, polygon_vertices=None, min_support=0.98):
    """Warp the moving crop into the reference crop grid in original coordinates.

    All geometry stays in the original detector plane: output pixel (u, v) is
    original reference coordinate (origin+local), the carried matrix maps
    moving-original to reference-original, and the backward map is evaluated at
    moving crop-local sampling coordinates.  Returns Lab shifts on the ref crop
    grid plus the evidenced common mask.
    """
    ref_rgb = np.asarray(ref_rgb, dtype=np.uint8)
    mov_rgb = np.asarray(mov_rgb, dtype=np.uint8)
    ref_valid = np.asarray(ref_valid, dtype=bool)
    mov_valid = np.asarray(mov_valid, dtype=bool)
    height, width = ref_rgb.shape[:2]
    if mov_rgb.shape[:2] != mov_valid.shape or ref_rgb.shape[:2] != ref_valid.shape:
        raise InputError("A handover crop image and its support mask disagree in size.")

    if polygon_vertices is not None and len(polygon_vertices) >= 3:
        local_vertices = np.asarray(polygon_vertices, dtype=float) - np.asarray(ref_origin, dtype=float)
        selection = polygon_mask(local_vertices, (height, width))
    else:
        selection = np.ones((height, width), dtype=bool)

    yy, xx = np.indices((height, width), dtype=float)
    ref_orig_x = xx + float(ref_origin[0])
    ref_orig_y = yy + float(ref_origin[1])
    grid = np.stack([ref_orig_x, ref_orig_y], axis=-1).reshape(-1, 2)
    backward = np.linalg.inv(matrix)
    mapped = apply_transform(grid, backward).reshape(height, width, 2)
    mapped_mov_x = mapped[..., 0]
    mapped_mov_y = mapped[..., 1]
    local_x = mapped_mov_x - float(mov_origin[0])
    local_y = mapped_mov_y - float(mov_origin[1])

    support_weight = map_coordinates(
        mov_valid.astype(float), [local_y, local_x], order=1, mode="grid-constant", cval=0.0,
    )
    mov_lab = rgb_lab(mov_rgb)
    warped_channels = []
    for channel in range(3):
        numerator = map_coordinates(
            np.where(mov_valid, mov_lab[..., channel], 0.0),
            [local_y, local_x], order=1, mode="grid-constant", cval=0.0,
        )
        warped = np.full((height, width), np.nan, dtype=float)
        accepted = support_weight >= min_support
        warped[accepted] = numerator[accepted] / np.maximum(support_weight[accepted], 1e-12)
        warped_channels.append(warped)
    warped_lab = np.stack(warped_channels, axis=-1)
    ref_lab = rgb_lab(ref_rgb)
    shift = warped_lab - ref_lab
    magnitude = np.linalg.norm(shift, axis=-1)
    mov_has = np.isfinite(warped_lab).all(axis=-1) & (support_weight >= min_support)
    common = selection & ref_valid & mov_has
    return {
        "selection": selection, "common": common, "shift": shift, "magnitude": magnitude,
        "support_weight": support_weight, "mapped_mov_x": mapped_mov_x, "mapped_mov_y": mapped_mov_y,
    }


def summarise_diff(diff, minimum_delta):
    common = diff["common"]
    shift = diff["shift"]
    magnitude = diff["magnitude"]
    count = int(common.sum())
    sample = magnitude[common]
    relative = np.median(shift[common], axis=0) if count else np.zeros(3)
    visibility = value_range(minimum_delta, "Minimum Lab change", 0.05, 90)
    significant = common & (magnitude >= visibility)
    luma = shift[..., 0]
    chromatic = np.linalg.norm(shift[..., 1:], axis=-1)
    purely_light = significant & (chromatic < np.abs(luma) * 0.5)
    many_colour = np.abs(luma) < chromatic * 0.5
    mostly_colour = significant & many_colour
    statistics = {
        "common_measured_pixels": count,
        "changed_pixels": int(significant.sum()),
        "largely_light": int(purely_light.sum()),
        "largely_chromatic": int(mostly_colour.sum()),
        "median_delta_lab": rounded(float(np.median(sample)), 4) if count else None,
        "p90_delta_lab": rounded(float(np.percentile(sample, 90)), 4) if count else None,
        "minimum_delta": visibility,
    }
    changes = [
        {
            "cue": name,
            "median": rounded(float(value), 4),
            "p90_absolute": rounded(float(np.percentile(np.abs(shift[..., n][common]), 90)), 4) if count else None,
        }
        for n, (name, value) in enumerate(zip(("Lightness", "Green/red", "Blue/yellow"), relative, strict=True))
    ]
    return {"statistics": statistics, "changes": changes}


def reading_rows(diff, ref_origin):
    common = diff["common"]
    shift = diff["shift"]
    magnitude = diff["magnitude"]
    rows = []
    for local_y, local_x in zip(*np.nonzero(common), strict=True):
        rows.append([
            int(local_x + ref_origin[0]), int(local_y + ref_origin[1]),
            int(local_x), int(local_y),
            rounded(float(shift[local_y, local_x, 0]), 5),
            rounded(float(shift[local_y, local_x, 1]), 5),
            rounded(float(shift[local_y, local_x, 2]), 5),
            rounded(float(magnitude[local_y, local_x]), 5),
        ])
    return rows


READING_HEADERS = [
    "column_original", "row_original", "local_column", "local_row",
    "delta_lightness", "delta_green_red", "delta_blue_yellow", "delta_e",
]
EDGE_HEADERS = [
    "reference_column_original", "reference_row_original", "category",
    "authorization_missing_weight", "capture_missing_weight",
    "mapped_moving_column_original", "mapped_moving_row_original",
    "auth_outside_valid_taps", "uncaptured_taps", "detail",
]


def csv_bytes(headers, rows):
    buffer = StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8-sig")


# ---------------------------------------------------------------------------
# Edge scope classification with the two distinct causes
# ---------------------------------------------------------------------------

def classify_edge_limits(ref_frame, mov_frame, ref_region, mov_region, diff):
    """Partition non-recomputable candidate pixels by why the package lacks taps."""
    left1, top1, right1, bottom1 = ref_region
    left2, top2, right2, bottom2 = mov_region
    ref_valid_crop = ref_frame.valid[top1:bottom1, left1:right1]
    selection = diff["selection"]
    candidate = selection & ref_valid_crop
    common = diff["common"]
    blocked = candidate & ~common

    mapped_x = diff["mapped_mov_x"]
    mapped_y = diff["mapped_mov_y"]
    x0 = np.floor(mapped_x).astype(np.int64)
    y0 = np.floor(mapped_y).astype(np.int64)
    frac_x = mapped_x - x0
    frac_y = mapped_y - y0
    height_m, width_m = mov_frame.shape

    auth_missing_weight = np.zeros(candidate.shape, dtype=float)
    capture_missing_weight = np.zeros(candidate.shape, dtype=float)
    auth_tap_count = np.zeros(candidate.shape, dtype=np.int64)
    capture_tap_count = np.zeros(candidate.shape, dtype=np.int64)
    taps = (
        (x0, y0, (1 - frac_x) * (1 - frac_y)),
        (x0 + 1, y0, frac_x * (1 - frac_y)),
        (x0, y0 + 1, (1 - frac_x) * frac_y),
        (x0 + 1, y0 + 1, frac_x * frac_y),
    )
    for tap_x, tap_y, weight in taps:
        in_bounds = (tap_x >= 0) & (tap_x < width_m) & (tap_y >= 0) & (tap_y < height_m)
        safe_x = np.clip(tap_x, 0, width_m - 1)
        safe_y = np.clip(tap_y, 0, height_m - 1)
        full_valid = in_bounds & mov_frame.valid[safe_y, safe_x]
        in_auth = (tap_x >= left2) & (tap_x < right2) & (tap_y >= top2) & (tap_y < bottom2)
        auth_missing = ~in_auth & full_valid
        uncaptured = ~full_valid
        auth_missing_weight += weight * auth_missing
        capture_missing_weight += weight * uncaptured
        auth_tap_count += auth_missing.astype(np.int64)
        capture_tap_count += uncaptured.astype(np.int64)

    flag_auth = blocked & (auth_missing_weight > 1e-6)
    flag_capture = blocked & (capture_missing_weight > 1e-6)
    cat_auth = blocked & flag_auth & ~flag_capture
    cat_capture = blocked & flag_capture & ~flag_auth
    cat_both = blocked & flag_auth & flag_capture

    edge_rows = []
    samples = {REASON_AUTHORIZATION: [], REASON_NOT_CAPTURED: [], REASON_BOTH: []}
    category_masks = {
        REASON_AUTHORIZATION: cat_auth,
        REASON_NOT_CAPTURED: cat_capture,
        REASON_BOTH: cat_both,
    }
    for category, mask in category_masks.items():
        for local_y, local_x in zip(*np.nonzero(mask), strict=True):
            original_x = int(local_x + left1)
            original_y = int(local_y + top1)
            row = [
                original_x, original_y, category,
                rounded(float(auth_missing_weight[local_y, local_x]), 4),
                rounded(float(capture_missing_weight[local_y, local_x]), 4),
                rounded(float(mapped_x[local_y, local_x]), 3),
                rounded(float(mapped_y[local_y, local_x]), 3),
                int(auth_tap_count[local_y, local_x]),
                int(capture_tap_count[local_y, local_x]),
                f"auth_outside_valid_taps={int(auth_tap_count[local_y, local_x])};"
                f"uncaptured_taps={int(capture_tap_count[local_y, local_x])}",
            ]
            edge_rows.append(row)
            if len(samples[category]) < MAX_EDGE_SAMPLES:
                samples[category].append({
                    "reference_x": original_x, "reference_y": original_y,
                    "category": category,
                    "authorization_missing_weight": row[3],
                    "capture_missing_weight": row[4],
                    "mapped_moving_x": row[5], "mapped_moving_y": row[6],
                })

    reference_unsupported = int((selection & ~ref_valid_crop).sum())
    counts = {
        "candidate_pixels": int(candidate.sum()),
        "recomputable_pixels": int(common.sum()),
        "blocked_authorization_scope_pixels": int(flag_auth.sum()),
        "blocked_source_not_captured_pixels": int(flag_capture.sum()),
        "blocked_both_pixels": int(cat_both.sum()),
        "primary_category_counts": {
            REASON_RECOMPUTABLE: int(common.sum()),
            REASON_AUTHORIZATION: int(cat_auth.sum()),
            REASON_NOT_CAPTURED: int(cat_capture.sum()),
            REASON_BOTH: int(cat_both.sum()),
        },
        "reference_unsupported_pixels": reference_unsupported,
        "edge_row_count": len(edge_rows),
    }
    return {
        "counts": counts, "edge_rows": edge_rows, "edge_samples": samples,
        "category_masks": (cat_auth, cat_capture, cat_both),
        "ref_valid_crop": ref_valid_crop,
    }


# ---------------------------------------------------------------------------
# Marker coverage and feasible operations
# ---------------------------------------------------------------------------

def marker_coverage(markers, auths, supports=None):
    coverage = []
    for index, marker in enumerate(markers):
        if isinstance(marker, dict):
            reference = marker.get("reference")
            second = marker.get("second")
        else:
            reference, second = marker[0], marker[1]
        record = {"index": index, "reference": list(reference), "second": list(second),
                  "reference_covered": False, "moving_covered": False, "reasons": []}
        for role, point, auth, valid in (
            ("reference", reference, auths[0], supports[0] if supports is not None else None),
            ("moving", second, auths[1], supports[1] if supports is not None else None),
        ):
            try:
                x, y = float(point[0]), float(point[1])
            except (TypeError, ValueError, IndexError) as exc:
                raise InputError(f"Registration marker {index + 1} has invalid coordinates.") from exc
            left, top, right, bottom = auth["region"]
            inside = left <= x < right and top <= y < bottom
            supported = True
            if inside and valid is not None:
                local_x = int(round(x)) - left
                local_y = int(round(y)) - top
                supported = 0 <= local_y < valid.shape[0] and 0 <= local_x < valid.shape[1] \
                    and bool(valid[local_y, local_x])
            covered = inside and supported
            record[f"{role}_covered"] = covered
            if not inside:
                record["reasons"].append(f"{role}_marker_outside_authorized_region")
            elif not supported:
                record["reasons"].append(f"{role}_marker_pixel_without_support")
        record["covered"] = bool(record["reference_covered"] and record["moving_covered"])
        coverage.append(record)
    return coverage


def assess_capabilities(markers, auths, supports, recomputable_pixels):
    adopt_available = recomputable_pixels >= MIN_READING_PIXELS
    if adopt_available:
        adopt = {
            "available": True,
            "mode": "adopt_carried_previously_checked_alignment",
            "recomputable_pixels": recomputable_pixels,
            "reason": "The carried matrix and original coordinates reproduce evidenced local Lab differences inside the authorized overlap.",
        }
    else:
        adopt = {
            "available": False,
            "mode": "adopt_carried_previously_checked_alignment",
            "recomputable_pixels": recomputable_pixels,
            "reason": f"Only {recomputable_pixels} evidenced pixels remain; at least {MIN_READING_PIXELS} are required for a local colour summary.",
        }

    marker_list = list(markers or [])
    if not marker_list:
        independent = {
            "available": False,
            "reason_code": "no_registration_markers_in_record",
            "reason": "The carried alignment is a stated translation/transform without recorded marker pairs, so the receiver cannot refit it from marker images in this package.",
            "missing_markers": [], "missing_count": 0,
            "guidance": "Request the shareable alignment-point images or a marker-based registration record.",
        }
    else:
        coverage = marker_coverage(marker_list, auths, supports)
        missing = [item for item in coverage if not item["covered"]]
        if missing:
            independent = {
                "available": False,
                "reason_code": "alignment_marker_images_outside_authorization",
                "reason": "Some recorded alignment points are not inside the two authorized crops or lack support there, so independent alignment verification lacks the marker images.",
                "missing_markers": missing[:MAX_EDGE_SAMPLES],
                "missing_count": len(missing),
                "guidance": "Keep the receipt and request shareable original images covering the missing alignment markers; meanwhile the adopt-and-recompute mode remains available for the evidenced local scope.",
            }
        else:
            independent = {
                "available": True,
                "reason_code": None,
                "reason": f"All {len(coverage)} marker pairs lie inside the authorized crops with detector support; an independent marker refit is possible.",
                "missing_markers": [], "missing_count": 0,
            }

    return {
        "single_handover_sheet": {
            "available": True,
            "reason": "The package contains exactly one authoritative handover sheet (handover.json with the matching PDF rendering), hash-listed in manifest.json.",
        },
        "adopt_verified_alignment_recompute": adopt,
        "independent_registration_check": independent,
        "receipt": {
            "available": True,
            "reason": "The receiver can always record a delivery/integrity receipt when independent alignment evidence is insufficient.",
        },
    }


# ---------------------------------------------------------------------------
# Sender side: suggest regions and build the package
# ---------------------------------------------------------------------------

def _pair_record(store, result_id):
    result = store.find_result(result_id)
    handles = store.verify_result_sources(result)
    if len(handles) != 2:
        raise InputError("An authorized handover requires a saved two-photo colour-difference record.")
    if result.operation not in PAIR_COLOUR_OPERATIONS:
        raise InputError(
            "Authorized handover supports the dual-photo colour records "
            "(lab-pair 'Matched photo colour change' or settling-compare)."
        )
    matrix = _matrix(result.report.get("matrix"))
    return result, handles, matrix


def suggest_regions(store, result_id):
    result, handles, matrix = _pair_record(store, result_id)
    frames = [store.load_frame(handle) for handle in handles]
    polygon_vertices, _ = read_polygon(result.params.get("points"), frames[0].shape)
    margin = 12

    def suggested(vertices, shape):
        height, width = shape
        left = max(0, int(np.floor(vertices[:, 0].min())) - margin)
        top = max(0, int(np.floor(vertices[:, 1].min())) - margin)
        right = min(width, int(np.ceil(vertices[:, 0].max())) + 1 + margin)
        bottom = min(height, int(np.ceil(vertices[:, 1].max())) + 1 + margin)
        return [left, top, right, bottom]

    reference_region = suggested(polygon_vertices, frames[0].shape)
    moving_vertices = apply_transform(polygon_vertices, np.linalg.inv(matrix))
    moving_region = suggested(moving_vertices, frames[1].shape)
    align_info = result.report.get("registration", {}) or {}
    markers = align_info.get("markers", []) or []
    marker_preview = []
    for marker in markers:
        ref_point = marker.get("reference", [None, None])
        mov_point = marker.get("second", [None, None])
        marker_preview.append({
            "reference": ref_point, "second": mov_point,
            "reference_in_suggested": _point_in_region(ref_point, reference_region),
            "moving_in_suggested": _point_in_region(mov_point, moving_region),
        })
    return {
        "result_id": result.id,
        "operation": result.operation,
        "title": result.report.get("title", result.operation),
        "minimum_delta": result.params.get("minimum_delta", 8),
        "marker_model": align_info.get("model", result.params.get("model", "translation")),
        "captures": [
            {"role": "reference", "capture_id": handles[0].id, "name": handles[0].measurement.name,
             "width": handles[0].width, "height": handles[0].height, "valid_count": handles[0].valid_count,
             "suggested_region": reference_region},
            {"role": "moving", "capture_id": handles[1].id, "name": handles[1].measurement.name,
             "width": handles[1].width, "height": handles[1].height, "valid_count": handles[1].valid_count,
             "suggested_region": moving_region},
        ],
        "markers": marker_preview,
        "note": "Suggested rectangles cover the saved measurement polygon (and its mapped footprint) with a margin; edit them to the actually authorized regions before building.",
    }


def _point_in_region(point, region):
    try:
        x, y = float(point[0]), float(point[1])
    except (TypeError, ValueError, IndexError):
        return False
    left, top, right, bottom = region
    return left <= x < right and top <= y < bottom


@dataclass
class PreparedHandover:
    sheet: dict
    files: dict[str, bytes]


def prepare_handover(store, result_id, data):
    request = HandoverRequest.read(data)
    result, handles, matrix = _pair_record(store, result_id)
    grants = _assign_grants(request.grants, handles)
    frames = [store.load_frame(handle) for handle in handles]
    regions = [
        check_region(grants[0].region, frames[0].shape, "Reference authorization region"),
        check_region(grants[1].region, frames[1].shape, "Moving authorization region"),
    ]
    polygon_vertices, _ = read_polygon(result.params.get("points"), frames[0].shape)
    minimum_delta = value_range(result.params.get("minimum_delta", 8), "Minimum Lab change", 0.05, 90)

    ref_region = regions[0]
    mov_region = regions[1]
    ref_crop_rgb = frames[0].rgb[ref_region[1]:ref_region[3], ref_region[0]:ref_region[2]]
    ref_crop_valid = frames[0].valid[ref_region[1]:ref_region[3], ref_region[0]:ref_region[2]]
    mov_crop_rgb = frames[1].rgb[mov_region[1]:mov_region[3], mov_region[0]:mov_region[2]]
    mov_crop_valid = frames[1].valid[mov_region[1]:mov_region[3], mov_region[0]:mov_region[2]]

    diff = crop_colour_diff(
        ref_crop_rgb, ref_crop_valid, (ref_region[0], ref_region[1]),
        mov_crop_rgb, mov_crop_valid, (mov_region[0], mov_region[1]),
        matrix, polygon_vertices.tolist(),
    )
    scope_analysis = classify_edge_limits(frames[0], frames[1], ref_region, mov_region, diff)
    summary = summarise_diff(diff, minimum_delta)
    rows = reading_rows(diff, (ref_region[0], ref_region[1]))
    if len(rows) != scope_analysis["counts"]["recomputable_pixels"]:
        raise BrokenHandover("The recomputed reading count disagrees with the evidence mask.")

    reviews = store.review_history(result.id)
    latest = reviews[-1] if reviews else None
    align_info = result.report.get("registration", {}) or {}
    workspace = store.find_workspace(result.workspace_id)

    auth_payloads = []
    crop_arrays = [
        (handles[0], grants[0], ref_region, ref_crop_rgb, ref_crop_valid, REF_PHOTO_PATH, REF_SUPPORT_PATH),
        (handles[1], grants[1], mov_region, mov_crop_rgb, mov_crop_valid, MOV_PHOTO_PATH, MOV_SUPPORT_PATH),
    ]
    for role, (handle, grant, region, rgb_crop, valid_crop, photo_path, support_path) in zip(
        ("reference", "moving"), crop_arrays, strict=True,
    ):
        auth_payloads.append({
            "role": role,
            "capture_id": handle.id,
            "name": handle.measurement.name,
            "capture_time": handle.measurement.captured_at,
            "light_mode": handle.measurement.light_mode,
            "stage": handle.measurement.stage,
            "mm_per_pixel": handle.measurement.mm_per_pixel,
            "original_width": handle.width,
            "original_height": handle.height,
            "region": list(region),
            "origin": {"x": region[0], "y": region[1]},
            "crop_width": region[2] - region[0],
            "crop_height": region[3] - region[1],
            "grant_id": grant.grant_id,
            "granted_by": grant.granted_by,
            "grant_scope": grant.scope,
            "photo_member": photo_path,
            "support_member": support_path,
            "photo_pixel_sha256": hash_data(np.ascontiguousarray(rgb_crop).tobytes()),
            "support_pixel_sha256": hash_data(np.ascontiguousarray(valid_crop).tobytes()),
        })

    capabilities = assess_capabilities(
        align_info.get("markers", []) or [],
        auth_payloads,
        (ref_crop_valid, mov_crop_valid),
        scope_analysis["counts"]["recomputable_pixels"],
    )

    scope_payload = dict(scope_analysis["counts"])
    scope_payload.update({
        "recomputable_share_of_candidate": rounded(
            scope_analysis["counts"]["recomputable_pixels"] / max(1, scope_analysis["counts"]["candidate_pixels"]), 5,
        ),
        "edge_ledger_member": EDGE_LEDGER_PATH,
        "readings_member": READINGS_PATH,
        "summary_member": SUMMARY_PATH,
        "reason_catalog": REASON_CATALOG,
        "edge_samples": scope_analysis["edge_samples"],
    })

    alignment_qualification = (
        "The matrix and marker fit below are carried verbatim from the saved source record and are "
        "bound to its evidence fingerprint. "
        + (
            f"The source finding carries a latest 'verified' review by {latest['reviewer']} "
            f"at {latest['recorded_at']} (revision {latest['revision']}); the original alignment was part of that reviewed record."
            if latest is not None and latest["status"] == "verified"
            else f"The source finding's latest review state is '{latest['status'] if latest else 'unreviewed'}'; "
                 "the carried alignment has no recorded 'verified' decision in the source workbench, so a recipient "
                 "adopting it does so explicitly and may instead demand an independent marker check."
        )
    )

    sheet = {
        "schema": SCHEMA,
        "kind": SHEET_KIND,
        "sheet_id": uuid4().hex,
        "issued_at": now_iso(),
        "issuer_lab": request.issuer_lab,
        "operator": request.operator,
        "recipient_lab": request.recipient_lab,
        "grant_reference": request.grant_reference,
        "note": request.note,
        "coordinate_convention": COORDINATE_CONVENTION,
        "colour_convention": "Display-standard sRGB RGB decoded to CIELAB D65 with the SnowSection colour transform; delta is moving (second) minus reference (first).",
        "mm_per_pixel": ref_handle_px(handles),
        "identity": {
            "workspace_id": workspace["id"],
            "workspace_title": workspace["title"],
            "workspace_location": workspace.get("location", ""),
            "workspace_source": workspace.get("source"),
            "result_id": result.id,
            "operation": result.operation,
            "operation_title": result.report.get("title", result.operation),
            "result_created_at": result.created_at,
            "result_fingerprint": result.fingerprint,
        },
        "measurement": {
            "polygon": polygon_vertices.tolist(),
            "minimum_delta": minimum_delta,
            "parameter_model": result.params.get("model", "translation"),
        },
        "original_record": {
            "params": result.params,
            "statistics": result.report.get("statistics", {}),
            "review_history": reviews,
        },
        "alignment": {
            "matrix": matrix.tolist(),
            "model": align_info.get("model", result.params.get("model", "translation")),
            "rms_px": align_info.get("rms_px"),
            "inliers": align_info.get("inliers", 0),
            "design_condition": align_info.get("design_condition"),
            "marker_tolerance_px": result.params.get("marker_tolerance_px", 2.0),
            "markers": align_info.get("markers", []) or [],
            "review_status": latest["status"] if latest else "unreviewed",
            "reviewer": latest["reviewer"] if latest else "",
            "reviewed_at": latest["recorded_at"] if latest else None,
            "review_revision": latest["revision"] if latest else 0,
            "qualification": alignment_qualification,
        },
        "authorizations": auth_payloads,
        "scope": scope_payload,
        "capabilities": capabilities,
        "receiver_modes": [
            {"mode": "adopt_verified_alignment_recompute",
             "description_zh": "明示采用原来已核过的对位，只复算授权重叠内有证的局部色差。"},
            {"mode": "independent_registration_check",
             "description_zh": "用包内授权对位点原像独立重拟合对位并与原矩阵比对。"},
            {"mode": "receipt_only_wait_for_alignment_images",
             "description_zh": "对位证据不够时保留收件回执，等待可分享的对位原像；不得把收到旧记录或部分读数当作已复核整份原照。"},
        ],
        "review_qualification": {
            "single_authoritative_sheet": True,
            "sender_attestation": (
                "The issuing laboratory declares that every pixel-bearing member of this package is derived only "
                "from the two declared authorized regions of the two source photographs; the registration, coordinates "
                "and readings are copied from the original SnowSection record identified above without coordinate rescaling."
            ),
            "statements": [
                "This handover sheet is the single document the recipient should accept for review qualification; manifest.json only verifies member checksums.",
                "The package evidences only the two authorized regions and the recomputable overlap listed in scope. It is not a review of the complete original photographs.",
                "The original record's saved statistics are carried for traceability as the source full-evidence result; they are not re-certified by this handover.",
                "Edge readings marked 授权范围不够 need pixels outside an authorized crop but present in the original; widening the grant (not a retake) resolves them.",
                "Edge readings marked 原照没拍实 need pixels the original photo never captured; a retake or new exposure is required, independent of authorization.",
                "Receiving the ZIP, the old record or partial readings is a delivery event, not a verified review of the whole original record.",
            ],
        },
    }

    preview_bytes = render_handover_preview(
        diff["magnitude"], diff["common"], scope_analysis["category_masks"],
        polygon_local=polygon_vertices - np.asarray((ref_region[0], ref_region[1])),
    )
    summary_document = {
        "schema": SCHEMA,
        "kind": "local-colour-readings-summary",
        "coordinate_convention": COORDINATE_CONVENTION,
        "minimum_delta": minimum_delta,
        "reading_count": len(rows),
        **summary,
    }
    files = {
        SHEET_PATH: json_text({"schema": SCHEMA, "document": SHEET_KIND, "sheet": sheet}).encode("utf-8"),
        REF_PHOTO_PATH: _png(ref_crop_rgb),
        REF_SUPPORT_PATH: _png((ref_crop_valid.astype(np.uint8) * 255)),
        MOV_PHOTO_PATH: _png(mov_crop_rgb),
        MOV_SUPPORT_PATH: _png((mov_crop_valid.astype(np.uint8) * 255)),
        PREVIEW_PATH: preview_bytes,
        READINGS_PATH: csv_bytes(READING_HEADERS, rows),
        EDGE_LEDGER_PATH: csv_bytes(EDGE_HEADERS, scope_analysis["edge_rows"]),
        SUMMARY_PATH: json_text(summary_document).encode("utf-8"),
        SHEET_PDF_PATH: render_sheet_pdf(sheet, preview_bytes),
    }
    return PreparedHandover(sheet=sheet, files=files)


def ref_handle_px(handles):
    return float(handles[0].measurement.mm_per_pixel)


def _png(array):
    from .render import png_bytes
    return png_bytes(np.asarray(array, dtype=np.uint8))


def plan_payload(prepared):
    return {"verified_plan": True, "sheet": prepared.sheet}


def render_archive(files):
    listing = [
        {"path": path, "sha256": hash_data(data), "size": len(data)}
        for path, data in sorted(files.items(), key=lambda item: item[0])
    ]
    manifest = {
        "schema": SCHEMA,
        "document": MANIFEST_DOCUMENT,
        "sheet_path": SHEET_PATH,
        "files": listing,
    }
    archive_files = dict(files)
    archive_files[MANIFEST_PATH] = json_text(manifest).encode("utf-8")
    buffer = BytesIO()
    with ZipFile(buffer, mode="w", compression=ZIP_DEFLATED, compresslevel=4) as archive:
        for path in sorted(archive_files):
            archive.writestr(path, archive_files[path])
    data = buffer.getvalue()
    if len(data) > OUTPUT_MAX:
        raise InputError("The authorized handover exceeds the 60 MiB transport limit; choose narrower authorized regions.")
    return data


def build_handover_package(store, result_id, data):
    prepared = prepare_handover(store, result_id, data)
    return render_archive(prepared.files)


# ---------------------------------------------------------------------------
# Receiver side: strict verification
# ---------------------------------------------------------------------------

class BrokenHandover(InputError):
    """The received handover is internally inconsistent or fails its audit."""


@dataclass
class DecodedImage:
    rgb: np.ndarray
    valid: np.ndarray
    member: str


@dataclass
class HandoverPackage:
    digest: str
    manifest: dict
    document: dict
    sheet: dict
    files: dict[str, bytes]
    checks: list[dict]
    ref: DecodedImage
    mov: DecodedImage
    preview: bytes
    summary: dict
    readings_rows: list[dict]
    edge_rows: list[dict]
    capabilities: dict = field(default_factory=dict)
    consistency: dict = field(default_factory=dict)
    adopt_statistics: dict = field(default_factory=dict)


def _inventory(book):
    entries = book.infolist()
    if not 1 <= len(entries) <= MEMBER_MAX:
        raise BrokenHandover("The handover ZIP has an unsupported number of members.")
    names = Counter(entry.filename for entry in entries)
    if max(names.values()) != 1:
        raise BrokenHandover("The handover ZIP repeats a member path.")
    observed = {}
    expanded = 0
    for entry in entries:
        name = entry.filename
        if entry.is_dir() or name not in EXPECTED_FILES:
            raise BrokenHandover(f"The handover contains an unsupported member path: {name}")
        if entry.flag_bits & 1:
            raise BrokenHandover("Encrypted handover packages cannot be verified.")
        if entry.file_size < 1 or entry.file_size > FILE_MAX:
            raise BrokenHandover("A handover member exceeds the size limit.")
        expanded += entry.file_size
        if expanded > TOTAL_MAX:
            raise BrokenHandover("The uncompressed handover exceeds the verification budget.")
        observed[name] = entry
    if set(observed) != EXPECTED_FILES:
        missing = sorted(EXPECTED_FILES - set(observed))
        extra = sorted(set(observed) - EXPECTED_FILES)
        raise BrokenHandover(f"The handover must contain exactly the declared member set (missing {missing}, extra {extra}).")
    return observed


def _decode_photo(data, label):
    try:
        with Image.open(BytesIO(data)) as opened:
            if opened.format != "PNG":
                raise BrokenHandover(f"{label} must be a PNG crop.")
            rgb = np.asarray(opened.convert("RGB"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        if isinstance(exc, BrokenHandover):
            raise
        raise BrokenHandover(f"{label} cannot be decoded as a PNG image.") from exc
    return rgb


def _decode_support(data, label):
    try:
        with Image.open(BytesIO(data)) as opened:
            if opened.format != "PNG":
                raise BrokenHandover(f"{label} must be a monochrome PNG support mask.")
            gray = np.asarray(opened.convert("L"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        if isinstance(exc, BrokenHandover):
            raise
        raise BrokenHandover(f"{label} support mask cannot be decoded.") from exc
    return gray >= 128


def _read_csv_rows(data, label):
    text = data.decode("utf-8-sig")
    rows = list(csv.DictReader(StringIO(text)))
    if not rows:
        raise BrokenHandover(f"{label} contains no data rows.")
    return rows


def inspect_handover(data):
    if hasattr(data, "read"):
        data = data.read(OUTPUT_MAX + 1)
    if not isinstance(data, (bytes, bytearray)) or not 0 < len(data) <= OUTPUT_MAX:
        raise InputError("Choose a nonempty handover ZIP of at most 60 MiB.")
    digest = hash_data(bytes(data))
    try:
        book = ZipFile(BytesIO(bytes(data)))
    except BadZipFile as exc:
        raise InputError("The handover ZIP cannot be read.") from exc
    with book:
        members = _inventory(book)
        try:
            manifest = load_json_doc(book.read(members[MANIFEST_PATH]), "handover manifest")
        except (BadZipFile, OSError) as exc:
            raise BrokenHandover("The handover manifest cannot be read.") from exc
        if manifest.get("schema") != SCHEMA or manifest.get("document") != MANIFEST_DOCUMENT:
            raise BrokenHandover("This handover schema is not supported by this workbench.")
        claims = sequence(manifest.get("files"), "Handover file claims",
                          len(EXPECTED_FILES) - 1, len(EXPECTED_FILES) - 1)
        contents = {}
        checks = []
        claimed_paths = set()
        for raw_claim in claims:
            claim = mapping(raw_claim, "Handover file claim")
            path = claim.get("path")
            if not isinstance(path, str) or path not in members or path == MANIFEST_PATH or path in claimed_paths:
                raise BrokenHandover("The manifest lists an unavailable or repeated member.")
            claimed_paths.add(path)
            entry = members[path]
            if entry.file_size != claim.get("size"):
                raise BrokenHandover(f"The size claim for {path} does not match the archive member.")
            payload = book.read(entry)
            if hash_data(payload) != claim.get("sha256"):
                raise BrokenHandover(f"Checksum mismatch for handover member {path}.")
            contents[path] = payload
            checks.append({"path": path, "sha256": hash_data(payload), "size": len(payload), "verified": True})
        if claimed_paths != EXPECTED_FILES - {MANIFEST_PATH}:
            raise BrokenHandover("The manifest file listing does not cover every handover member.")

        document = load_json_doc(contents[SHEET_PATH], "handover sheet")
        if document.get("schema") != SCHEMA or document.get("document") != SHEET_KIND:
            raise BrokenHandover("The package has no supported authoritative handover sheet.")
        sheet = mapping(document.get("sheet"), "Handover sheet")
        if sheet.get("kind") != SHEET_KIND or not isinstance(sheet.get("sheet_id"), str):
            raise BrokenHandover("The handover sheet identity is invalid.")
        record_id(sheet["sheet_id"], "handover sheet")
        identity = mapping(sheet.get("identity"), "Handover identity")
        record_id(identity["result_id"], "original result")

        auths = sequence(sheet.get("authorizations"), "Authorization regions", 2, 2)
        auth_by_role = {}
        for raw_auth in auths:
            auth = mapping(raw_auth, "Authorization record")
            role = auth.get("role")
            if role not in PIXEL_MEMBERS or role in auth_by_role:
                raise BrokenHandover("The handover must contain one reference and one moving authorization.")
            region = parse_region_coords(auth.get("region"), f"{role} authorization")
            if list(region) != auth.get("region"):
                raise BrokenHandover(f"The {role} authorization region is not a whole-pixel rectangle.")
            auth_by_role[role] = auth

        images = {}
        for role in ("reference", "moving"):
            photo_path, support_path = PIXEL_MEMBERS[role]
            auth = auth_by_role[role]
            region = tuple(auth["region"])
            height = region[3] - region[1]
            width = region[2] - region[0]
            rgb = _decode_photo(contents[photo_path], f"{role} authorized photo")
            valid = _decode_support(contents[support_path], f"{role} support mask")
            if rgb.shape != (height, width, 3):
                raise BrokenHandover(f"The {role} photo is not cropped to its declared authorization region.")
            if valid.shape != (height, width):
                raise BrokenHandover(f"The {role} support mask is not cropped to its declared region.")
            if hash_data(np.ascontiguousarray(rgb).tobytes()) != auth.get("photo_pixel_sha256"):
                raise BrokenHandover(f"The {role} photo pixels do not match the sheet's pixel hash.")
            if hash_data(np.ascontiguousarray(valid).tobytes()) != auth.get("support_pixel_sha256"):
                raise BrokenHandover(f"The {role} support pixels do not match the sheet's mask hash.")
            images[role] = DecodedImage(rgb, valid, photo_path)

        preview = contents[PREVIEW_PATH]
        preview_rgb = _decode_photo(preview, "Result preview")
        ref_region = tuple(auth_by_role["reference"]["region"])
        if preview_rgb.shape[:2] != (ref_region[3] - ref_region[1], ref_region[2] - ref_region[0]):
            raise BrokenHandover("The result preview is not confined to the reference authorized crop grid.")
        if contents[SHEET_PDF_PATH][:5] != b"%PDF-":
            raise BrokenHandover("The handover sheet PDF member is not a PDF document.")

        summary = load_json_doc(contents[SUMMARY_PATH], "Colour summary")
        if summary.get("kind") != "local-colour-readings-summary":
            raise BrokenHandover("The readings summary has an unsupported kind.")
        readings_rows = _read_csv_rows(contents[READINGS_PATH], "Local colour readings")
        expected_readings = summary.get("statistics", {}).get("common_measured_pixels")
        if len(readings_rows) != expected_readings:
            raise BrokenHandover("The readings CSV row count disagrees with the summary.")
        for row in readings_rows:
            x = int(row["column_original"])
            y = int(row["row_original"])
            if not (ref_region[0] <= x < ref_region[2] and ref_region[1] <= y < ref_region[3]):
                raise BrokenHandover("A reading coordinate lies outside the reference authorization region.")

        edge_rows = _read_csv_rows(contents[EDGE_LEDGER_PATH], "Edge ledger")
        edge_counts = Counter(row["category"] for row in edge_rows)
        primary = sheet.get("scope", {}).get("primary_category_counts", {})
        for category in (REASON_AUTHORIZATION, REASON_NOT_CAPTURED, REASON_BOTH):
            if edge_counts.get(category, 0) != primary.get(category, -1):
                raise BrokenHandover("The edge ledger category counts disagree with the handover scope.")

        package = HandoverPackage(
            digest=digest, manifest=manifest, document=document, sheet=sheet, files=contents,
            checks=checks, ref=images["reference"], mov=images["moving"], preview=preview,
            summary=summary, readings_rows=readings_rows, edge_rows=edge_rows,
        )
        adopt = recompute_adopt(package, make_csv=False)
        package.consistency = adopt["consistency"]
        package.adopt_statistics = adopt["statistics"]
        package.capabilities = assess_capabilities(
            sheet.get("alignment", {}).get("markers", []) or [],
            list(auth_by_role.values()),
            (package.ref.valid, package.mov.valid),
            adopt["statistics"]["common_measured_pixels"],
        )
        return package


def inspect_upload(upload):
    return inspect_handover(upload)


def public_inspection(package):
    return {
        "verified": True,
        "schema": SCHEMA,
        "package_sha256": package.digest,
        "sheet": package.sheet,
        "checks": package.checks,
        "consistency": package.consistency,
        "capabilities": package.capabilities,
        "adopt_statistics": package.adopt_statistics,
    }


# ---------------------------------------------------------------------------
# Receiver recomputation and independent alignment check
# ---------------------------------------------------------------------------

def _auth_origins(package):
    auths = {auth["role"]: auth for auth in package.sheet["authorizations"]}
    ref = auths["reference"]
    mov = auths["moving"]
    return (
        (ref["region"][0], ref["region"][1]),
        (mov["region"][0], mov["region"][1]),
        np.asarray(package.sheet["alignment"]["matrix"], dtype=float),
        float(package.sheet["measurement"]["minimum_delta"]),
        package.sheet["measurement"].get("polygon"),
    )


def recompute_adopt(package, make_csv=True):
    ref_origin, mov_origin, matrix, minimum_delta, polygon = _auth_origins(package)
    diff = crop_colour_diff(
        package.ref.rgb, package.ref.valid, ref_origin,
        package.mov.rgb, package.mov.valid, mov_origin,
        matrix, polygon,
    )
    result = summarise_diff(diff, minimum_delta)
    rows = reading_rows(diff, ref_origin)
    fresh = {"statistics": result["statistics"], "changes": result["changes"]}
    shipped = {"statistics": package.summary.get("statistics", {}),
               "changes": package.summary.get("changes", [])}
    differences = []
    for section in ("statistics", "changes"):
        if fresh[section] != shipped[section]:
            differences.append(section)
    consistency = {
        "matches_shipped_summary": not differences,
        "differing_sections": differences,
        "note": "Fresh recomputation from the packaged authorized crops and carried matrix.",
    }
    payload = {
        "mode": "adopt_verified_alignment_recompute",
        "alignment_adopted": {
            "matrix": matrix.tolist(),
            "source_result_id": package.sheet["identity"]["result_id"],
            "source_fingerprint": package.sheet["identity"]["result_fingerprint"],
            "original_review_status": package.sheet["alignment"].get("review_status"),
            "coordinate_convention": package.sheet["coordinate_convention"],
        },
        "statistics": result["statistics"],
        "changes": result["changes"],
        "row_count": len(rows),
        "sample_rows": rows[:120],
        "consistency": consistency,
    }
    if make_csv:
        payload["csv"] = csv_bytes(READING_HEADERS, rows)
    return payload


def recompute_adopt_csv(package):
    return recompute_adopt(package, make_csv=True)["csv"]


def _validate_receiver_markers(raw):
    markers = sequence(raw, "Receiver alignment markers", 1, 18)
    pairs = []
    for item in markers:
        entry = mapping(item, "Receiver marker")
        reference = sequence(entry.get("reference"), "Reference marker", 2, 2)
        second_value = entry.get("second", entry.get("secondary"))
        second = sequence(second_value, "Moving marker", 2, 2)
        pairs.append({"reference": [float(reference[0]), float(reference[1])],
                      "second": [float(second[0]), float(second[1])]})
    return pairs


def independent_alignment_check(package, receiver_markers=None):
    sheet = package.sheet
    alignment = sheet["alignment"]
    matrix = np.asarray(alignment["matrix"], dtype=float)
    auths = {auth["role"]: auth for auth in sheet["authorizations"]}
    ref_auth = auths["reference"]
    mov_auth = auths["moving"]

    if receiver_markers is not None:
        pairs = _validate_receiver_markers(receiver_markers)
        source = "receiver_supplied_marker_pairs"
    else:
        carried = alignment.get("markers", []) or []
        pairs = [{"reference": marker["reference"], "second": marker["second"]} for marker in carried]
        source = "carried_marker_coordinates"

    if not pairs:
        return {
            "available": False, "source": source,
            "reason_code": "no_registration_markers_in_record",
            "reason": "No marker pairs are recorded in this handover's alignment block; the carried alignment is a stated transform.",
            "missing_markers": [], "missing_count": 0,
            "guidance": RECEIPT_NEXT_STEP,
        }

    coverage = marker_coverage(pairs, [ref_auth, mov_auth], (package.ref.valid, package.mov.valid))
    missing = [item for item in coverage if not item["covered"]]
    if missing:
        return {
            "available": False, "source": source,
            "reason_code": "alignment_marker_images_outside_authorization",
            "reason": "The marker points needed for an independent alignment refit are not all present as authorized, supported crop pixels.",
            "missing_markers": missing[:MAX_EDGE_SAMPLES],
            "missing_count": len(missing),
            "guidance": "Issue and keep the receipt, then request shareable alignment original images covering the missing markers.",
        }

    origin_ref = (ref_auth["region"][0], ref_auth["region"][1])
    origin_mov = (mov_auth["region"][0], mov_auth["region"][1])
    local_markers = [{
        "reference": [pair["reference"][0] - origin_ref[0], pair["reference"][1] - origin_ref[1]],
        "secondary": [pair["second"][0] - origin_mov[0], pair["second"][1] - origin_mov[1]],
    } for pair in pairs]
    tolerance = float(alignment.get("marker_tolerance_px", 2.0) or 2.0)
    params = {"model": alignment.get("model", "translation"),
              "marker_tolerance_px": tolerance, "markers": local_markers}
    ref_shape = package.ref.rgb.shape[:2]
    mov_shape = package.mov.rgb.shape[:2]
    try:
        fitted_local, fit_info = fit_registration(
            SimpleNamespace(shape=ref_shape), SimpleNamespace(shape=mov_shape), params,
        )
    except InputError as exc:
        return {"available": False, "source": source,
                "reason_code": "marker_fit_failed", "reason": str(exc),
                "missing_markers": [], "missing_count": 0,
                "guidance": "Check the marker correspondence or request the alignment images."}

    carried_local = _translation(-origin_ref[0], -origin_ref[1]) @ matrix @ _translation(origin_mov[0], origin_mov[1])
    translation_delta = float(np.linalg.norm(fitted_local[:2, 2] - carried_local[:2, 2]))
    rms = fit_info.get("rms_px")
    agrees = bool(rms is not None and rms <= tolerance and translation_delta <= tolerance + 0.5)
    fitted_original = _translation(origin_ref[0], origin_ref[1]) @ fitted_local @ _translation(-origin_mov[0], -origin_mov[1])
    return {
        "available": True,
        "source": source,
        "agrees_with_carried": agrees,
        "tolerance_px": tolerance,
        "rms_px": rms,
        "inliers": fit_info.get("inliers"),
        "design_condition": fit_info.get("design_condition"),
        "translation_delta_px": rounded(translation_delta, 4),
        "carried_matrix_original": matrix.tolist(),
        "refit_matrix_original": fitted_original.tolist(),
        "fit_markers": fit_info.get("markers", []),
        "conclusion": (
            "The independent marker refit agrees with the carried registration within tolerance; "
            "the recipient may record alignment verification for the evidenced scope."
            if agrees else
            "The independent marker refit disagrees with the carried alignment beyond tolerance; "
            "do not adopt the carried matrix until the discrepancy is resolved with shareable alignment images."
        ),
    }


# ---------------------------------------------------------------------------
# Receiver receipt
# ---------------------------------------------------------------------------

def issue_receipt(package, recipient_lab, note="", operator=""):
    recipient = text_value(recipient_lab or "", "Recipient laboratory", 120, required=True)
    note_text = text_value(note or "", "Receipt note", 700, required=False)
    operator_text = text_value(operator or "", "Recipient operator", 60, required=False)
    sheet = package.sheet
    return {
        "kind": RECEIPT_KIND,
        "receipt_id": uuid4().hex,
        "issued_at": now_iso(),
        "package_schema": SCHEMA,
        "package_sha256": package.digest,
        "sheet_id": sheet["sheet_id"],
        "issuer_lab": sheet.get("issuer_lab", ""),
        "recipient_lab": recipient,
        "operator": operator_text,
        "note": note_text,
        "identity": sheet["identity"],
        "integrity": {
            "checked_members": len(package.checks),
            "single_sheet": True,
            "pixel_audit": True,
            "consistency_matches": package.consistency.get("matches_shipped_summary", False),
        },
        "scope": sheet.get("scope", {}),
        "capabilities": package.capabilities,
        "statement": RECEIPT_STATEMENT,
        "next_step": RECEIPT_NEXT_STEP,
    }


def receipt_pdf_bytes(receipt):
    return render_receipt_pdf(receipt)

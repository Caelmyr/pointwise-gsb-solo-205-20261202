"""Render and interrogate the committed rail strip and the retake guide."""

from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .render import heatmap, png_bytes
from .values import InputError, value_range

COMMITTED = "committed"
RETAKE = "retake"

FRAME_TINTS = (
    (98, 180, 232),
    (154, 220, 160),
    (224, 177, 247),
)
AMBIGUOUS_TINT = (248, 193, 70)
MISSING_TINT = (213, 143, 235)
CANDIDATE_BOX = (248, 193, 70)
CUT_TINT = (246, 114, 113)
RAIL_INK = (232, 238, 244)
PANEL = (24, 30, 38)


def _tint(image, mask, colour, fill=0.55):
    if not np.any(mask):
        return image
    output = image.astype(float)
    output[mask] = (1 - fill) * output[mask] + fill * np.array(colour)
    return np.rint(output).astype(np.uint8)


def strip_rgb(arrays, configuration=None, view=COMMITTED):
    if view not in (COMMITTED, RETAKE):
        raise InputError("Choose the committed strip or the retake guide.")
    image, _ = heatmap(arrays["main"], arrays["support"], configuration or {"palette": "gray"})
    ambiguous = arrays["ambiguous"].astype(bool)
    missing = arrays["missing_evidence"].astype(bool)
    candidate = arrays["candidate_zone"].astype(bool)
    if view == RETAKE:
        # Retake guide: the full candidate range stays visible and marked so a
        # colleague knows which middle interval still needs to be photographed.
        image = _tint(image, candidate, CANDIDATE_BOX, 0.35)
        image = _tint(image, ambiguous, AMBIGUOUS_TINT, 0.6)
        image = _tint(image, missing, MISSING_TINT, 0.6)
    else:
        # Committed strip: withhold every pixel that is not an exactly located
        # supported original pixel, including gaps inside the committed window.
        image = _tint(image, ambiguous & arrays["committed_window"], AMBIGUOUS_TINT, 0.6)
        withheld = ~arrays["support"].astype(bool)
        image[withheld] = PANEL
    return image


def rail_png(result, arrays, configuration, view):
    core = strip_rgb(arrays, configuration, view)
    report = result.report
    scale = report["statistics"]["mm_per_pixel"]
    height, width, _ = core.shape
    header, footer = 46, 64
    plate = Image.new("RGB", (width, height + header + footer), PANEL)
    plate.paste(Image.fromarray(core), (0, header))
    draw = ImageDraw.Draw(plate)
    font = ImageFont.load_default(size=13)
    small = ImageFont.load_default(size=11)
    title = "Committed measured strip (exact original-image positions only)" if view == COMMITTED else "Retake guide (full candidate range; middle interval still unconfirmed)"
    draw.text((10, 9), title, fill=RAIL_INK, font=font)
    draw.text((10, 27), report.get("captures", [{}])[0].get("name", "Rail strip"), fill=(170, 182, 194), font=small)

    # Frame boundary ticks from the exact source planes.
    source_frame = arrays["source_frame"]
    for frame_index, tint in enumerate(FRAME_TINTS):
        columns = np.where(np.any(source_frame == frame_index, axis=0))[0]
        if len(columns) == 0:
            continue
        left, right = int(columns.min()), int(columns.max())
        draw.line((left, header + 4, left, header + 14), fill=tint, width=1)
        draw.line((right, header + 4, right, header + 14), fill=tint, width=1)
        draw.text((left + 2, header + 16), f"photo {frame_index + 1}", fill=tint, font=small)

    # Cut lines at the committed window edges.
    window = arrays["committed_window"]
    kept_cols = np.where(np.any(window, axis=0))[0]
    if len(kept_cols):
        for edge in (int(kept_cols.min()), int(kept_cols.max())):
            draw.line((edge, header, edge, header + height), fill=CUT_TINT, width=1)

    # Millimetre ruler at the bottom.
    ruler_top = header + height + 8
    draw.line((0, ruler_top, width, ruler_top), fill=RAIL_INK, width=1)
    step_mm = 20 if width * scale > 120 else 10
    step_px = max(1, int(round(step_mm / scale)))
    for col in range(0, width, step_px):
        draw.line((col, ruler_top, col, ruler_top + 7), fill=RAIL_INK, width=1)
        draw.text((col + 2, ruler_top + 12), f"{col * scale:g}", fill=RAIL_INK, font=small)
    draw.text((10, ruler_top + 30), "rail position in millimetres", fill=(170, 182, 194), font=small)

    if view == RETAKE:
        for entry in report.get("ambiguous_ranges", []):
            left, right = entry["left_px"], entry["right_px"]
            draw.rectangle((left, header, max(left, right - 1), header + height - 1), outline=AMBIGUOUS_TINT, width=2)
            draw.text((left + 3, header + 3), f"retake {entry['left_mm']:g}–{entry['right_mm']:g} mm",
                      fill=AMBIGUOUS_TINT, font=small)
        for entry in report.get("missing_evidence_ranges", []):
            left, right = entry["left_px"], entry["right_px"]
            draw.rectangle((left, header, max(left, right - 1), header + height - 1), outline=MISSING_TINT, width=2)
    out = BytesIO()
    plate.save(out, format="PNG", optimize=False)
    return out.getvalue()


def provenance(arrays, report, rail_x_px, row=None):
    height, width = arrays["main"].shape
    col = int(value_range(rail_x_px, "Rail column", 0, width - 1))
    if row is None:
        # Column-level answer: exact only when every measured row agrees.
        frames_here = {int(v) for v in np.unique(arrays["source_frame"][:, col]) if v >= 0}
        if arrays["ambiguous"][0, col]:
            return {"rail_x_px": col, "status": "ambiguous_candidate",
                    "candidates": _column_candidates(report, col)}
        if arrays["missing_evidence"][:, col].any() and not frames_here:
            return {"rail_x_px": col, "status": "missing_evidence",
                    "unsupported_source_frames": _missing_frames(report, col)}
        if len(frames_here) == 1:
            frame_index = next(iter(frames_here))
            source_cols = {int(v) for v in np.unique(arrays["source_column"][:, col]) if v >= 0}
            station = _station(report, col)
            return {
                "rail_x_px": col,
                "status": station["status"] if station else "exact_original",
                "frame": frame_index + 1, "frame_name": _frame_name(report, frame_index),
                "source_column_px": sorted(source_cols),
                "unsupported_rows": station.get("unsupported_rows", 0) if station else 0,
            }
        return {"rail_x_px": col, "status": "unmeasured"}
    row = int(value_range(row, "Rail row", 0, height - 1))
    if arrays["ambiguous"][row, col]:
        return {"rail_x_px": col, "rail_y_px": row, "status": "ambiguous_candidate",
                "candidates": _column_candidates(report, col)}
    frame_index = int(arrays["source_frame"][row, col])
    if frame_index < 0:
        if arrays["missing_evidence"][row, col]:
            return {"rail_x_px": col, "rail_y_px": row, "status": "missing_evidence",
                    "unsupported_source_frames": _missing_frames(report, col)}
        return {"rail_x_px": col, "rail_y_px": row, "status": "unmeasured"}
    return {
        "rail_x_px": col, "rail_y_px": row, "status": "exact_original",
        "frame": frame_index + 1, "frame_name": _frame_name(report, frame_index),
        "source_column_px": int(arrays["source_column"][row, col]),
    }


def _station(report, col):
    for station in report.get("stations", []):
        if station["rail_x_px"] == col:
            return station
    return None


def _column_candidates(report, col):
    station = _station(report, col)
    if station is None:
        return []
    return station.get("competing_origins", [])


def _missing_frames(report, col):
    station = _station(report, col)
    return station.get("unsupported_source_frames", []) if station else []


def _frame_name(report, frame_index):
    captures = report.get("captures", [])
    if frame_index < len(captures):
        return captures[frame_index].get("name")
    return None


def recheck_station(previous_report, current_report, station_id):
    """Re-check one stable rail marker after a new end-span measurement.

    Station identifiers are rail coordinates, so the same marker can be located
    in the older saved layout and in a freshly computed one.  The original
    candidate set and the previous decision remain available on the old result.
    """
    old = next((item for item in previous_report.get("stations", []) if item["station_id"] == station_id), None)
    new = next((item for item in current_report.get("stations", []) if item["station_id"] == station_id), None)
    if old is None:
        raise InputError("The station id does not exist in the older saved rail result.")
    if new is None:
        return {"station_id": station_id, "present_before": True, "present_now": False,
                "status_now": "outside_current_rail", "same_status": False}
    same = old["status"] == new["status"] and old.get("frame") == new.get("frame") \
        and old.get("source_column_px") == new.get("source_column_px")
    return {
        "station_id": station_id,
        "present_before": True,
        "present_now": True,
        "status_before": old["status"],
        "status_now": new["status"],
        "exact_origin_before": {"frame": old.get("frame"), "source_column_px": old.get("source_column_px")},
        "exact_origin_now": {"frame": new.get("frame"), "source_column_px": new.get("source_column_px")},
        "candidates_now": new.get("competing_origins", []),
        "same_status": same,
        "previous_result_retained": True,
    }

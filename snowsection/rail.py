"""Three-frame rail layout for a long snow-section strip.

The solver never picks one locally plausible displacement per seam and forces the
frames together.  Every combination of the per-seam displacement candidates is
enumerated as one global layout, and only layouts whose three frames jointly
reproduce the independently measured end-to-end physical span are retained.

Each rail pixel keeps an exact provenance (which original frame, which original
column) only when every retained layout sends it to the same supported original
pixel.  When two original pixels could land on one rail position, or when an
original pixel lacks measured support, the position is reported as a candidate
or as missing evidence; blended or invented pixels are never written into an
exact original-image marker.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np

from .colour import rgb_luma
from .values import InputError, integer, mapping, rounded, sequence, value_range

FRAME_COUNT = 3
MAX_CANDIDATES_PER_SEAM = 4
MAX_RAIL_WIDTH = 2400
MAX_RAIL_HEIGHT = 1024
NO_SOURCE = -1
ORIGIN_STRIDE = 2048


@dataclass(frozen=True)
class RailFrame:
    luma: np.ndarray
    valid: np.ndarray
    name: str
    width: int
    height: int
    mm_per_pixel: float


def _rail_frames(frames):
    if len(frames) != FRAME_COUNT:
        raise InputError("The rail strip solver needs exactly three ordered profile photographs.")
    scales = [frame.metadata.mm_per_pixel for frame in frames]
    if max(scales) / min(scales) - 1.0 > 0.02:
        raise InputError("The three photographs must share one ruler scale (within two percent).")
    heights = {frame.shape[0] for frame in frames}
    if len(heights) != 1:
        raise InputError("Translational rail alignment needs photographs of the same pixel height.")
    rail = []
    for frame in frames:
        rail.append(
            RailFrame(
                rgb_luma(frame.rgb).astype(np.float32), frame.valid, frame.metadata.name,
                frame.shape[1], frame.shape[0], frame.metadata.mm_per_pixel,
            )
        )
    return rail


def _seam_candidates(payload, seam_index, width_left, width_right):
    entries = sequence(payload, f"Seam {seam_index + 1} displacement candidates", 1, MAX_CANDIDATES_PER_SEAM)
    shifts = []
    for entry in entries:
        item = mapping(entry, "Displacement candidate")
        if "shift_px" in item:
            shift = integer(item.get("shift_px"), f"Seam {seam_index + 1} candidate shift (px)", 0,
                            width_left + width_right)
        elif "overlap_px" in item:
            overlap = integer(item.get("overlap_px"), f"Seam {seam_index + 1} overlap (px)", 1,
                              min(width_left, width_right))
            shift = width_left - overlap
        else:
            raise InputError("Each seam candidate needs shift_px (or overlap_px) and an evidence note.")
        note = str(item.get("evidence", ""))[:200]
        shifts.append((int(shift), note))
    unique, seen = [], set()
    for shift, note in shifts:
        if shift not in seen:
            seen.add(shift)
            unique.append((shift, note))
    return unique


def _ranges(columns):
    if not columns:
        return []
    ranges = []
    start = previous = columns[0]
    for col in columns[1:]:
        if col == previous + 1:
            previous = col
            continue
        ranges.append((start, previous + 1))
        start = previous = col
    ranges.append((start, previous + 1))
    return ranges


def _origin_key(frame_index, source_col):
    return frame_index * ORIGIN_STRIDE + source_col + 1


def _decode_key(keys):
    values = np.asarray(keys, dtype=np.int64) - 1
    return values // ORIGIN_STRIDE, values % ORIGIN_STRIDE


def solve_rail(frames, params):
    rail = _rail_frames(frames)
    options = mapping(params, "Rail layout parameters")
    seam_payload = options.get("seams")
    if not isinstance(seam_payload, Sequence) or isinstance(seam_payload, str) or len(seam_payload) != FRAME_COUNT - 1:
        raise InputError("Provide two seam entries, one for each adjoining photograph pair.")
    seams = [
        _seam_candidates(seam_payload[0], 0, rail[0].width, rail[1].width),
        _seam_candidates(seam_payload[1], 1, rail[1].width, rail[2].width),
    ]
    measured_span_mm = value_range(options.get("end_span_mm"), "Measured end-to-end span (mm)", 0.1, 100000)
    tolerance_mm = value_range(options.get("span_tolerance_mm", 1.0), "End span tolerance (mm)", 0.001, 1000)
    station_pitch_px = integer(options.get("station_pitch_px", 12), "Station ledger pitch (px)", 1, 200)
    mm_per_pixel = rail[0].mm_per_pixel
    measured_span_px = measured_span_mm / mm_per_pixel
    tolerance_px = tolerance_mm / mm_per_pixel

    combinations = list(product(seams[0], seams[1]))
    layout_rows, kept = [], []
    for index, ((shift_a, note_a), (shift_b, note_b)) in enumerate(combinations, 1):
        right_edge = shift_a + shift_b + rail[2].width
        residual_px = right_edge - measured_span_px
        row = {
            "layout_id": index,
            "seam1_shift_px": shift_a,
            "seam2_shift_px": shift_b,
            "frame3_right_edge_px": right_edge,
            "predicted_span_mm": rounded(right_edge * mm_per_pixel, 4),
            "span_residual_mm": rounded(residual_px * mm_per_pixel, 4),
            "kept": False,
            "rejection": "",
        }
        if shift_a <= 0 or shift_b <= 0:
            row["rejection"] = "A frame would not advance along the rail."
        elif shift_a >= rail[0].width + rail[1].width or shift_b >= rail[1].width + rail[2].width:
            row["rejection"] = "The displacement leaves the adjoining frames without a shared rail interval."
        elif abs(residual_px) > tolerance_px:
            row["rejection"] = "The three-frame span disagrees with the measured end-to-end position."
        else:
            row["kept"] = True
            kept.append((shift_a, shift_b, right_edge))
        layout_rows.append(row)
    if not kept:
        raise InputError(
            "No joint layout reproduces the measured end-to-end span within tolerance. "
            "Add another seam candidate or a fresh middle-frame measurement instead of forcing a fit."
        )

    height = rail[0].height
    canvas_width = max(right_edge for _, _, right_edge in kept)
    if canvas_width > MAX_RAIL_WIDTH or height > MAX_RAIL_HEIGHT or canvas_width * height > 8_000_000:
        raise InputError("The retained rail layouts create a strip larger than this workstation can store.")

    # Accumulate, per rail pixel, the distinct supported original pixels that
    # retained layouts map onto it.  Zero means "no supported origin recorded".
    origin_layers = np.zeros((len(kept), height, canvas_width), dtype=np.int32)
    coverage = np.zeros((height, canvas_width), dtype=np.int16)
    for layer_index, (shift_a, shift_b, _) in enumerate(kept):
        offsets = (0, shift_a, shift_a + shift_b)
        for frame_index, item in enumerate(rail):
            start = offsets[frame_index]
            span = min(item.width, canvas_width - start)
            if span <= 0:
                continue
            destination = slice(start, start + span)
            keys = np.where(
                item.valid[:, :span],
                _origin_key(frame_index, np.arange(span, dtype=np.int32))[None, :],
                0,
            )
            plane = origin_layers[layer_index]
            plane[:, destination] = np.maximum(plane[:, destination], keys)
            coverage[:, destination] += 1

    distinct = np.zeros((height, canvas_width), dtype=np.int16)
    first_key = np.zeros((height, canvas_width), dtype=np.int32)
    for layer in origin_layers:
        present = layer > 0
        distinct += present & (first_key != 0) & (first_key != layer)
        update = present & (first_key == 0)
        first_key[update] = layer[update]
    distinct += (first_key > 0).astype(np.int16)

    # A column is ambiguous when any row in it has competing supported origins.
    ambiguous_columns = np.any(distinct > 1, axis=0)
    ambiguous = np.broadcast_to(ambiguous_columns[None, :], (height, canvas_width)).copy()

    supported = first_key > 0
    missing_evidence = (coverage > 0) & ~supported & ~ambiguous
    candidate_zone = ambiguous | missing_evidence
    support = supported & ~ambiguous

    source_frame = np.full((height, canvas_width), NO_SOURCE, dtype=np.int8)
    source_column = np.full((height, canvas_width), NO_SOURCE, dtype=np.int32)
    main = np.full((height, canvas_width), np.nan, dtype=np.float32)
    if np.any(support):
        frame_index, source_col = _decode_key(first_key[support])
        frame_index = np.asarray(frame_index)
        source_col = np.asarray(source_col)
        rows_index, cols_index = np.nonzero(support)
        source_frame[support] = frame_index.astype(np.int8)
        source_column[support] = source_col.astype(np.int32)
        values = np.empty(len(rows_index), dtype=np.float32)
        for frame_id in range(FRAME_COUNT):
            chosen = frame_index == frame_id
            if np.any(chosen):
                values[chosen] = rail[frame_id].luma[rows_index[chosen], source_col[chosen]]
        main[support] = values

    deterministic_cols = np.flatnonzero(
        np.any(support, axis=0) & ~ambiguous_columns
    )
    committed_left = int(deterministic_cols.min())
    committed_right = int(deterministic_cols.max())
    ambiguous_ranges = _ranges(np.flatnonzero(ambiguous_columns).tolist())
    missing_cols = np.flatnonzero(np.any(missing_evidence, axis=0) & ~ambiguous_columns).tolist()
    missing_ranges = _ranges(missing_cols)

    pair_rows = []
    for seam_index, candidates in enumerate(seams):
        for shift, note in candidates:
            pair_rows.append({
                "seam": seam_index + 1,
                "shift_px": shift,
                "overlap_px": rail[seam_index].width - shift,
                "shift_mm": rounded(shift * mm_per_pixel, 4),
                "evidence_note": note,
            })

    stations = _station_ledger(
        rail, kept, ambiguous_columns, station_pitch_px, mm_per_pixel,
        committed_left, committed_right, ambiguous_ranges, missing_ranges,
    )

    statistics = {
        "retained_layouts": len(kept),
        "enumerated_layouts": len(combinations),
        "rail_width_px": canvas_width,
        "committed_left_px": committed_left,
        "committed_right_px": committed_right,
        "committed_measured_pixels": int(support.sum()),
        "ambiguous_pixels": int(ambiguous.sum()),
        "missing_evidence_pixels": int(missing_evidence.sum()),
        "measured_end_span_mm": rounded(measured_span_mm, 4),
        "span_tolerance_mm": rounded(tolerance_mm, 4),
        "mm_per_pixel": rounded(mm_per_pixel, 6),
    }
    report = {
        "title": "Three-photograph rail strip layout",
        "statistics": statistics,
        "pair_candidates": pair_rows,
        "layouts": layout_rows,
        "ambiguous_ranges": [
            {"left_px": left, "right_px": right,
             "left_mm": rounded(left * mm_per_pixel, 3), "right_mm": rounded(right * mm_per_pixel, 3)}
            for left, right in ambiguous_ranges
        ],
        "missing_evidence_ranges": [
            {"left_px": left, "right_px": right,
             "left_mm": rounded(left * mm_per_pixel, 3), "right_mm": rounded(right * mm_per_pixel, 3)}
            for left, right in missing_ranges
        ],
        "stations": stations,
        "legend": (
            "Only layouts jointly matching the measured end span are kept. Exact original-image markers exist "
            "solely where every retained layout maps to one supported source pixel; ambiguous and unsupported "
            "positions are reported separately and never blended into a precise marker."
        ),
    }
    arrays = {
        "main": main,
        "support": support,
        "ambiguous": ambiguous,
        "candidate_zone": candidate_zone,
        "missing_evidence": missing_evidence,
        "source_frame": source_frame,
        "source_column": source_column,
        "committed_window": _window_mask(height, canvas_width, committed_left, committed_right),
    }
    return report, arrays


def _window_mask(height, width, left, right):
    mask = np.zeros((height, width), dtype=bool)
    mask[:, left : right + 1] = True
    return mask


def _station_ledger(rail, kept, ambiguous_columns, pitch, mm_per_pixel,
                    committed_left, committed_right, ambiguous_ranges, missing_ranges):
    width = len(ambiguous_columns)
    offsets_per_layout = [(0, shift_a, shift_a + shift_b) for shift_a, shift_b, _ in kept]
    boundary_cols = {0, committed_left, committed_right, rail[0].width - 1, width - 1}
    for offsets in offsets_per_layout:
        for frame_index, item in enumerate(rail):
            boundary_cols.add(offsets[frame_index])
            boundary_cols.add(min(offsets[frame_index] + item.width - 1, width - 1))
    for left, right in ambiguous_ranges + missing_ranges:
        boundary_cols.update(range(left, min(right, width)))
        boundary_cols.add(min(right, width - 1))
    pitch_cols = set(range(0, width, pitch))
    columns = sorted((c for c in boundary_cols | pitch_cols if 0 <= c < width))

    rows = []
    for rail_col in columns:
        origins, unsupported = set(), set()
        supported_frames = set()
        for offsets in offsets_per_layout:
            for frame_index, item in enumerate(rail):
                start = offsets[frame_index]
                if start <= rail_col < start + item.width:
                    source_col = rail_col - start
                    supported_rows = int(item.valid[:, source_col].sum())
                    if supported_rows:
                        origins.add((frame_index, source_col, supported_rows))
                        supported_frames.add(frame_index)
                    else:
                        unsupported.add(frame_index)
        unsupported -= supported_frames
        row_gaps = sum(
            item.height - item.valid[:, rail_col - offsets[frame_index]].sum()
            for offsets in offsets_per_layout
            for frame_index, item in enumerate(rail)
            if offsets[frame_index] <= rail_col < offsets[frame_index] + item.width
        )
        if ambiguous_columns[rail_col]:
            status = "ambiguous_candidate"
            frame_index = source_col = supported_rows = None
            candidates = [
                {"frame": idx + 1, "frame_name": rail[idx].name,
                 "source_column_px": col, "supported_rows": rows}
                for idx, col, rows in sorted(origins)
            ]
        elif origins:
            frame_index, source_col, supported_rows = next(iter(origins))
            status = "exact_original_with_gaps" if unsupported or row_gaps else "exact_original"
            candidates = []
        else:
            status = "missing_evidence"
            frame_index = source_col = supported_rows = None
            candidates = []
        rows.append({
            "station_id": f"rail-x-{rail_col:04d}",
            "rail_x_px": rail_col,
            "rail_x_mm": rounded(rail_col * mm_per_pixel, 4),
            "status": status,
            "frame": None if frame_index is None else frame_index + 1,
            "frame_name": None if frame_index is None else rail[frame_index].name,
            "source_column_px": source_col,
            "supported_rows": supported_rows,
            "unsupported_rows": int(row_gaps),
            "unsupported_source_frames": sorted(index + 1 for index in unsupported),
            "competing_origins": candidates,
        })
    return rows

"""Offset-compensated changes between recorded snow-section stages."""

import numpy as np
from scipy.ndimage import binary_dilation

from .colour import luminance_from_frame, rgb_lab
from .panel import ORTHOGONAL, component_box, component_center, labelled_regions, read_window, column_contrast, _columns
from .registration import fit_registration
from .spatial import warp
from .values import InputError, integer, rounded, value_range


def check_stages(first, second):
    if (first.metadata.stage, second.metadata.stage) != ("before", "after"):
        raise InputError("Select the recorded before photograph first and the recorded after photograph second.")
    illumination = first.metadata.light_mode
    if illumination == "unrecorded" or second.metadata.light_mode != illumination:
        raise InputError("Use two photographed stages under the same documented illumination.")


def _registered_channels(first, second, options):
    matrix, fit = fit_registration(first, second, options)
    channels = np.moveaxis(rgb_lab(second.rgb), -1, 0)
    projected = [warp(channel, second.valid, matrix, first.shape) for channel in channels]
    target = np.stack([entry[0] for entry in projected], axis=-1)
    support = (projected[0][1] >= .98) & np.isfinite(target).all(axis=2)
    return target, support, matrix, fit


def settling_comparison(first, second, options):
    check_stages(first, second)
    window = read_window(first, options)
    registered, second_seen, matrix, fit = _registered_channels(first, second, options)
    common = window.seen & second_seen
    if np.count_nonzero(common) < 32:
        raise InputError("The settling comparison needs at least 32 jointly observed pixels.")
    reference = rgb_lab(first.rgb)
    delta = registered - reference
    magnitude = np.linalg.norm(delta, axis=-1)
    limit = value_range(options.get("change_delta", 8), "Minimum visible colour difference", .5, 80)
    minimum = integer(options.get("minimum_pixels", 18), "Minimum changed patch pixels", 3, 20000)
    changed = common & (magnitude >= limit)
    candidates, boxes, omitted = labelled_regions(changed, minimum, 80)
    numbers = np.zeros_like(candidates)
    rows = []
    unsupported = window.domain & ~common
    uncertain_edge = binary_dilation(unsupported, structure=ORTHOGONAL)
    for row_index, (key, slices, size) in enumerate(boxes, 1):
        area = candidates[slices] == key
        numbers[slices][area] = row_index
        local_delta = delta[slices][area]
        rows.append({
            "patch": row_index, "pixels": size, "area_mm2": rounded(size * window.pitch**2, 5),
            "bounds_xyxy": component_box(slices), "centre_xy": component_center(area, slices),
            "median_lightness_delta": rounded(np.median(local_delta[:, 0]), 4),
            "median_green_red_delta": rounded(np.median(local_delta[:, 1]), 4),
            "median_blue_yellow_delta": rounded(np.median(local_delta[:, 2]), 4),
            "touches_missing_support": bool(np.any(area & uncertain_edge[slices])),
        })
    named = numbers > 0
    return {
        "title": "Before / after settling comparison", "annotation": window.outline.tolist(),
        "statistics": {
            "common_pixels": int(common.sum()), "measured_area_mm2": window.area(common),
            "changed_pixels": int(named.sum()), "changed_area_mm2": window.area(named),
            "unmeasured_pixels": int(unsupported.sum()), "visible_patches": len(rows),
            "additional_patches": omitted, "median_delta_lab": rounded(np.median(magnitude[common]), 4),
        },
        "change_patches": rows, "registration": fit, "matrix": matrix.tolist(),
        "legend": "Only common measured pixels contribute to the Lab difference. A change reports photographed appearance.",
    }, {
        "main": np.where(common, magnitude, np.nan), "support": common, "gaps": unsupported,
        "unusual": named, "warm": named & (delta[..., 0] > 0),
        "cold": named & (delta[..., 0] < 0), "category": numbers,
    }



def settlement_profile(first, second, options):
    check_stages(first,second)
    win = read_window(first,options)
    matrix,fit = fit_registration(first,second,options)
    light, measured = luminance_from_frame(second)
    aligned, weight = warp(light,measured,matrix,first.shape)
    seen = win.domain & np.isfinite(aligned) & (weight>=.98)
    radius = integer(options.get("sample_radius",2),"Vertical comparison half-window",1,12)
    cutoff = value_range(options.get("minimum_contrast",.065),"Supported boundary contrast",.004,.9)
    tolerance = value_range(options.get("max_settle_mm",7),"Maximum station displacement",win.pitch,50)
    max_move = int(np.floor(tolerance/win.pitch))
    reference = column_contrast(win.light,win.seen,radius)
    recovered = column_contrast(aligned,seen,radius)
    track = np.zeros(first.shape,dtype=bool)
    pending = np.zeros(first.shape,dtype=bool)
    rows = []
    signed = []
    for x in _columns(win,options):
        candidates = np.where(np.isfinite(reference[:,x]),-reference[:,x],-np.inf)
        before = int(np.argmax(candidates))
        lower = max(0,before-max_move)
        upper = min(first.shape[0],before+max_move+1)
        scores = np.where(np.isfinite(recovered[lower:upper,x]),-recovered[lower:upper,x],-np.inf)
        offset = int(np.argmax(scores))
        verified = candidates[before]>=cutoff and scores[offset]>=cutoff
        if verified:
            after = lower+offset
            travel = (after-before)*win.pitch
            track[min(before,after):max(before,after)+1,x] = True
            signed.append(travel)
        else:
            if candidates[before]>=cutoff:
                pending[before,x] = True
            after = None
            travel = None
        rows.append({"column":int(x),"original_y":before if candidates[before]>=cutoff else None,
                     "settled_y":after,"relative_offset_mm":rounded(travel,4) if verified else None,
                     "state":"paired boundaries" if verified else "withheld"})
    stats = {"stations":len(rows),"matched_stations":len(signed),"withheld_stations":len(rows)-len(signed),
             "median_offset_mm":rounded(np.median(signed),4) if signed else None,
             "largest_downward_mm":rounded(max(signed),4) if signed else None,
             "largest_upward_mm":rounded(min(signed),4) if signed else None}
    common = win.seen&seen
    return {"title":"Relative layer displacement","annotation":win.outline.tolist(),"statistics":stats,
            "stations":rows,"transform":matrix.tolist(),"registration":fit,
            "legend":"The same station follows a darkening boundary within the chosen physical distance after camera alignment."},        {"main":np.where(common,win.light,np.nan),"support":common,
         "path":binary_dilation(track,structure=ORTHOGONAL)&common,"uncertain":pending,"gaps":win.domain&~common}

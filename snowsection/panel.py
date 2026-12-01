"""Native-grid layer, thin-band and repeated coverage measurements."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, label, uniform_filter1d

from .colour import luminance_from_frame
from .registration import fit_registration
from .spatial import read_polygon, warp
from .values import InputError, integer, member, rounded, value_range


ORTHOGONAL = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


@dataclass(frozen=True)
class Window:
    outline: np.ndarray
    domain: np.ndarray
    seen: np.ndarray
    light: np.ndarray
    pitch: float

    @property
    def missing(self):
        return self.domain & ~self.seen

    def area(self, mask):
        return rounded(int(np.count_nonzero(mask)) * self.pitch**2, 6)

    def coverage(self):
        recovered = int(self.seen.sum())
        total = int(self.domain.sum())
        return {"window_pixels": total, "measured_pixels": recovered,
                "unmeasured_pixels": total - recovered, "measured_area_mm2": self.area(self.seen),
                "unmeasured_area_mm2": self.area(self.missing)}


def read_window(frame, options, *, require_pixels=True):
    outline, domain = read_polygon(options.get("points"), frame.shape)
    luminance, valid = luminance_from_frame(frame)
    seen = domain & valid
    if require_pixels and not np.any(seen):
        raise InputError("The selected section has no measured pixels.")
    return Window(outline, domain, seen, luminance, frame.metadata.mm_per_pixel)


def component_box(slices):
    y, x = slices
    return [x.start, y.start, x.stop, y.stop]


def component_center(component, slices):
    y, x = np.nonzero(component)
    return [rounded(x.mean()+slices[1].start, 3), rounded(y.mean()+slices[0].start, 3)]


def labelled_regions(mask, minimum, maximum):
    from scipy.ndimage import find_objects

    groups, _ = label(mask, structure=ORTHOGONAL)
    sites = find_objects(groups)
    counts = np.bincount(groups.ravel())
    ids = sorted((i for i in range(1, len(counts)) if counts[i]>=minimum),
                 key=lambda i: (-counts[i], i))
    return groups, [(i, sites[i-1], int(counts[i])) for i in ids[:maximum]], max(0,len(ids)-maximum)


def _signal(light, valid, half_span):
    size = 2*half_span + 1
    supported = uniform_filter1d(valid.astype(float), size, axis=0, mode="constant")
    total = uniform_filter1d(np.where(valid,light,0.0), size, axis=0, mode="constant")
    return np.divide(total, supported, out=np.full_like(total,np.nan), where=supported>=1-1e-9)


def column_contrast(light, support, radius):
    averaged = _signal(light, support, radius)
    step = radius + 1
    contrast = np.full_like(averaged, np.nan)
    contrast[step:-step] = averaged[2*step:] - averaged[:-2*step]
    return contrast


def _columns(window, settings):
    spacing = value_range(settings.get("station_mm", 2.4),"Horizontal station interval in millimetres",.15,100)
    columns = np.flatnonzero(window.domain.any(axis=0))
    stride = max(1, round(spacing/window.pitch))
    if not len(columns):
        raise InputError("Draw a window containing a layer to measure.")
    return columns[::stride]


def _datum(settings, height):
    return value_range(settings.get("datum_y", 84), "Origin row for depth", 0, height-1)


def _layers(window, options):
    radius = integer(options.get("sample_radius", 2), "Vertical comparison half-window", 1, 12)
    cutoff = value_range(options.get("minimum_contrast", .05), "Minimum linear luminance change", .003, .9)
    return column_contrast(window.light, window.seen, radius), cutoff


def _base_layers(window):
    return {"main": np.where(window.seen,window.light,np.nan), "support":window.seen, "gaps":window.missing}


def trace_interface(frame, options):
    win = read_window(frame, options)
    strengths, cutoff = _layers(win, options)
    direction = member(options.get("direction","fall"),("fall","rise","either"),"Expected contrast direction")
    if direction == "either":
        scores = np.abs(strengths)
    else:
        scores = strengths if direction == "rise" else -strengths
    datum = _datum(options,frame.shape[0])
    track = np.zeros(frame.shape, dtype=bool)
    rows = []
    depths = []
    geometry = []
    for x in _columns(win,options):
        values = np.where(np.isfinite(scores[:,x]) & win.domain[:,x],scores[:,x],-np.inf)
        y = int(np.argmax(values))
        measured = values[y]>=cutoff
        if measured:
            depths.append((y-datum)*win.pitch)
            track[y,x] = True
            geometry.append([int(x),y])
        rows.append({"column":int(x),"row":y if measured else None,
                     "depth_mm":rounded(depths[-1],4) if measured else None,
                     "contrast":rounded(strengths[y,x],5) if measured else None,
                     "state":"measured contrast" if measured else "withheld"})
    results = {"station_count":len(rows),"measured_stations":len(depths),"withheld_stations":len(rows)-len(depths),
               "first_depth_mm":rounded(min(depths),4) if depths else None,
               "median_depth_mm":rounded(np.median(depths),4) if depths else None,
               "last_depth_mm":rounded(max(depths),4) if depths else None}
    return {"title":"Layer boundary stations","annotation":win.outline.tolist(),"geometry":geometry,
            "statistics":results,"stations":rows,
            "legend":"A station uses a measured contrast on both faces of the step. Depth increases downward from the marked datum."},         _base_layers(win) | {"path":binary_dilation(track,structure=ORTHOGONAL)&win.seen,
                            "edge":np.isfinite(strengths)&(scores>=cutoff)}


def _paired_edges(signal, cutoff, near, far, width_scale):
    drops = np.flatnonzero(np.isfinite(signal)&(signal <= -cutoff))
    best = None
    accepted_strength = 0
    for top in drops:
        candidates = np.arange(top+near,min(len(signal),top+far+1))
        if not len(candidates):
            continue
        rank = np.where(np.isfinite(signal[candidates]),signal[candidates],-np.inf)
        index = int(np.argmax(rank))
        score = min(float(-signal[top]),float(rank[index]))
        bottom = int(candidates[index])
        if bottom <= top or score < cutoff or score <= accepted_strength:
            continue
        best = int(top),bottom,(bottom-top)*width_scale,score
        accepted_strength = score
    return best


def band_thickness(frame, options):
    win = read_window(frame,options)
    signal, cutoff = _layers(win,options)
    low = value_range(options.get("min_mm",1.2),"Minimum band thickness",win.pitch,90)
    high = value_range(options.get("max_mm",6),"Maximum band thickness",low,100)
    near = max(1,int(np.ceil(low/win.pitch)))
    far = int(np.floor(high/win.pitch))
    identity = np.zeros(frame.shape,dtype=bool)
    rows = []
    thicknesses = []
    for x in _columns(win,options):
        possible = _paired_edges(signal[:,x],cutoff,near,far,win.pitch)
        if possible is not None:
            top,bottom,value,strength = possible
            if not win.seen[top:bottom+1,x].all():
                possible = None
        if possible is None:
            rows.append({"column":int(x),"top":None,"base":None,"thickness_mm":None,
                         "state":"two supported flanks not found"})
        else:
            thicknesses.append(value)
            identity[top:bottom+1,x] = True
            rows.append({"column":int(x),"top":top,"base":bottom,"thickness_mm":rounded(value,4),
                         "weaker_edge":rounded(strength,5),"state":"two measured flanks"})
    stats = {"station_count":len(rows),"complete_stations":len(thicknesses),
             "withheld_stations":len(rows)-len(thicknesses),
             "minimum_thickness_mm":rounded(min(thicknesses),4) if thicknesses else None,
             "median_thickness_mm":rounded(np.median(thicknesses),4) if thicknesses else None,
             "maximum_thickness_mm":rounded(max(thicknesses),4) if thicknesses else None}
    return {"title":"Thin layer thickness","annotation":win.outline.tolist(),"statistics":stats,
            "stations":rows,"legend":"Dark band thickness uses a measured fall and rise on the same column and supported intervening pixels."},         _base_layers(win) | {"selection":binary_dilation(identity,structure=ORTHOGONAL)&win.seen}


def _paired_luminance(first, second, options):
    win = read_window(first,options,require_pixels=False)
    matrix, fit = fit_registration(first,second,options)
    other, valid = luminance_from_frame(second)
    aligned, support = warp(other,valid,matrix,first.shape)
    seen = win.domain & np.isfinite(aligned) & (support>=.98)
    return win,aligned,seen,matrix,fit


def paired_coverage(first, second, options):
    win,aligned,seen,matrix,fit = _paired_luminance(first,second,options)
    both = win.seen & seen
    ref_only = win.seen & ~seen
    next_only = seen & ~win.seen
    neither = win.domain & ~(win.seen|seen)
    classes = (("Both photographs",both),("Reference only",ref_only),("Second only",next_only),("Unobserved in both",neither))
    rows = [{"availability":name,"pixels":int(part.sum()),"area_mm2":win.area(part)} for name,part in classes]
    return {"title":"Paired section coverage","annotation":win.outline.tolist(),"transform":matrix.tolist(),
            "registration":fit,"statistics":{"common_pixels":int(both.sum()),"common_area_mm2":win.area(both),
                 "one_photo_pixels":int((ref_only|next_only).sum()),"neither_pixels":int(neither.sum())},
            "coverage":rows,"legend":"Geometric overlap and measured support are shown separately in reference pixels."},         {"main":np.where(win.seen|seen,np.where(win.seen,win.light,aligned),np.nan),
         "support":win.seen|seen,"selection":both,"gaps":neither,"first_only":ref_only,"second_only":next_only}


def lens_evidence(first, second, options):
    if first.metadata.light_mode != "transmitted" or second.metadata.light_mode not in ("raking","reflected"):
        raise InputError("Place the transmitted exposure first and the raking or reflected exposure second.")
    if first.metadata.stage != second.metadata.stage:
        raise InputError("The paired lens observations must share the same recorded stage.")
    win,aligned,other,shift,fit = _paired_luminance(first,second,options)
    lower = value_range(options.get("transmitted_max",.37),"Dark reference limit",.04,.9)
    upper = value_range(options.get("oblique_max",.52),"Dark second exposure limit",.04,.9)
    minimum = integer(options.get("minimum_pixels",18),"Minimum shared region pixels",3,20000)
    both = win.seen & other
    candidate = both & (win.light<=lower) & (aligned<=upper)
    disagreements = both & ((win.light<=lower) ^ (aligned<=upper))
    groups,sites,omitted = labelled_regions(candidate,minimum,60)
    selected = np.zeros(first.shape,dtype=bool)
    rows = []
    missing = win.domain & ~both
    adjacent = binary_dilation(missing,structure=ORTHOGONAL)
    for number,(identity,sub,count) in enumerate(sites,1):
        local = groups[sub] == identity
        selected[sub] |= local
        rows.append({"region":number,"pixels":count,"area_mm2":win.area(local),
                     "bounds_xyxy":component_box(sub),"centre_xy":component_center(local,sub),
                     "touches_unmeasured":bool(np.any(local&adjacent[sub]))})
    return {"title":"Paired ice-lens cues","annotation":win.outline.tolist(),"registration":fit,
            "transform":shift.tolist(),"statistics":{"co_visible_pixels":int(both.sum()),
                 "shared_cue_pixels":int(selected.sum()),"shared_cue_area_mm2":win.area(selected),
                 "light_disagreement_pixels":int(disagreements.sum()),"unresolved_pixels":int(missing.sum()),
                 "listed_regions":len(rows),"additional_regions":omitted},"regions":rows,
            "legend":"Shared dark features are optical cues. Unmeasured and one-light disagreements keep separate views."},         {"main":np.where(both,win.light,np.nan),"support":both,"selection":selected,
         "uncertain":disagreements,"gaps":missing}

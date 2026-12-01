"""Observed grain-like details and their physical footprint summaries."""

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter

from .panel import ORTHOGONAL, component_box, component_center, labelled_regions, read_window
from .values import InputError, integer, rounded, value_range


def grain_masks(frame, options):
    if frame.metadata.light_mode not in ("raking","reflected"):
        raise InputError("Choose an oblique or reflected view to inspect surface grains.")
    win = read_window(frame,options)
    width = value_range(options.get("relief_radius",2.1),"Expected grain relief radius in pixels",.5,10)
    limit = value_range(options.get("grain_contrast",.027),"Minimum local luminance contrast",.005,.5)
    weight = gaussian_filter(win.seen.astype(float),width,mode="constant")
    moments = gaussian_filter(np.where(win.seen,win.light,0),width,mode="constant")
    local = np.divide(moments,weight,out=np.full(win.light.shape,np.nan),where=weight>=.90)
    signal = np.where(win.seen,win.light-local,np.nan)
    return win,signal,win.seen&(signal>=limit)


def _ellipse(pixels):
    y,x = np.nonzero(pixels)
    if len(x)<3:
        return 0.0, 0.0, 0.0
    xy = np.vstack((x-x.mean(),y-y.mean()))
    eigenvalues,vectors = np.linalg.eigh(xy@xy.T / len(x))
    small,big = np.maximum(eigenvalues,0)
    u,v = vectors[:,1]
    eccentricity = np.sqrt(1-small/big) if big>1e-10 else 0.0
    return float(np.degrees(np.arctan2(v,u))%180), float(eccentricity), float(4*np.sqrt(big))


def grain_register(frame, options):
    win,signal,cues = grain_masks(frame,options)
    minimum = integer(options.get("minimum_pixels",3),"Minimum visible grain footprint",2,500)
    maximum = integer(options.get("maximum_pixels",185),"Maximum visible grain footprint",minimum,6000)
    max_rows = integer(options.get("display_limit",64),"Maximum listed footprints",1,100)
    groups,sites,omitted = labelled_regions(cues,minimum,frame.shape[0]*frame.shape[1])
    measurements = [(i,sub,count) for i,sub,count in sites if count<=maximum]
    distinct = np.zeros_like(groups,dtype=bool)
    repeated = np.zeros_like(groups,dtype=bool)
    uncertainty = binary_dilation(win.missing,structure=ORTHOGONAL)
    edge = win.domain & ~binary_erosion(win.domain,structure=ORTHOGONAL)
    uncertain_domain = edge | uncertainty | ~np.isfinite(signal)
    rows = []
    sizes = []
    for position,(ident,sub,count) in enumerate(measurements,1):
        portion = groups[sub]==ident
        partial = bool(np.any(portion&uncertain_domain[sub]))
        distinct[sub] |= portion
        if partial:
            repeated[sub] |= portion
        size = 2*win.pitch*np.sqrt(count/np.pi)
        if not partial:
            sizes.append(size)
        if position<=max_rows:
            angle, eccentricity, length = _ellipse(portion)
            rows.append({"grain":position,"detector_pixels":count,"centre_xy":component_center(portion,sub),
                         "bounds_xyxy":component_box(sub),"equivalent_diameter_mm":rounded(size,4) if not partial else None,
                         "principal_angle_degrees":rounded(angle,2) if not partial else None,
                         "eccentricity":rounded(eccentricity,4) if not partial else None,
                         "projected_major_axis_mm":rounded(length*win.pitch,4) if not partial else None,
                         "edge_state":"partial" if partial else "contained"})
    distinct_count = len(measurements)
    result = win.coverage() | {"detected_footprints":distinct_count,"contained_footprints":len(sizes),
            "partial_footprints":distinct_count-len(sizes),"displayed_grains":len(rows),
            "unlisted_grains":distinct_count-len(rows),"oversized_features":len(sites)-distinct_count+omitted,
            "median_diameter_mm":rounded(np.median(sizes),4) if sizes else None}
    readable = win.seen & np.isfinite(signal)
    return {"title":"Projected grain footprints","annotation":win.outline.tolist(),"statistics":result,
            "grains":rows,"legend":"Sizes identify individual local contrast footprints in this image. Partial edges leave measurements empty."},         {"main":np.where(readable,signal,np.nan),"support":readable,"selection":distinct,"uncertain":repeated,"gaps":win.missing}


def grain_density(frame, options):
    win,signal,cues = grain_masks(frame,options)
    side_mm = value_range(options.get("cell_mm",6),"Square side in millimetres",.5,75)
    minimum = value_range(options.get("required_fraction",.65),"Minimum evaluable fraction",.1,1)
    side = max(2,round(side_mm/win.pitch))
    y,x = np.nonzero(win.domain)
    projection = np.full(frame.shape,np.nan)
    adequate = np.zeros(frame.shape,dtype=bool)
    omitted = np.zeros(frame.shape,dtype=bool)
    rows = []
    fractions = []
    rank = 0
    for row in range(int(y.min()),int(y.max())+1,side):
        for col in range(int(x.min()),int(x.max())+1,side):
            idx = slice(row,row+side),slice(col,col+side)
            inside = win.domain[idx]
            total = int(inside.sum())
            if total==0:
                continue
            informative = inside & np.isfinite(signal[idx])
            pixels = int(informative.sum())
            observed = pixels/total
            accessible = observed>=minimum
            fraction = int((cues[idx]&informative).sum())/pixels if accessible else None
            rank += 1
            if accessible:
                projection[idx][informative] = fraction
                adequate[idx] |= informative
                fractions.append(fraction)
            else:
                omitted[idx] |= inside
            if len(rows)<360:
                rows.append({"cell":rank,"left":col,"top":row,"inside_pixels":total,"measured_pixels":pixels,
                             "measured_fraction":rounded(observed,5),
                             "grain_cue_fraction":rounded(fraction,5) if accessible else None})
    stats = {"cell_count":rank,"accepted_cells":len(fractions),"unmeasured_cells":rank-len(fractions),
             "displayed_cells":len(rows),"median_cue_fraction":rounded(np.median(fractions),5) if fractions else None,
             "cell_side_mm":rounded(side*win.pitch,4)}
    return {"title":"Layer grain coverage grid","annotation":win.outline.tolist(),"statistics":stats,"cells":rows,
            "legend":"The fraction is computed from measured local colour contrast within each physical square."},         {"main":projection,"support":adequate,"gaps":omitted,"selection":cues&adequate}

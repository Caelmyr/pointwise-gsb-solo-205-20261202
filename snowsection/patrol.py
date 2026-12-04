"""Paired round-trip patrol routing on measured original-image support.

A patrol job plans an outbound and a return track as one pair over the pixels
the original photograph actually measures. Each direction keeps its own edge
clearance, the two docking zones are shared, and outside those zones the return
keeps out of the swath the outbound pass photographs. The pair is chosen
jointly (a minimum-cost vertex-disjoint seed plus alternating constrained
improvement) so one direction's shortest line never strands the other.
"""

from collections import Counter
from dataclasses import dataclass
from io import BytesIO
import math

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .spatial import distance_to_invalid, polygon_mask, polygon_vertices
from .values import InputError, mapping, member, rounded, value_range


STRATEGIES = ("early_arrival", "loaded_return")
# Pair objective weights (outbound, return) for each dispatch strategy.
OBJECTIVE_WEIGHTS = {"early_arrival": (2.0, 1.0), "loaded_return": (1.0, 2.0)}
MAX_GRAPH_NODES = 420000
SEARCH_ROUNDS = 8
BLOCK_PENALTY = 3.0
EXPLORE_PENALTY = 0.8
STALE_LIMIT = 3
GEOMETRY_LIMIT = 1200


@dataclass(frozen=True)
class PatrolSpec:
    start_zone: tuple
    end_zone: tuple
    clearance_out_mm: float
    clearance_ret_mm: float
    photo_range_mm: float
    strategy: str

    def payload(self):
        return {
            "start_zone": [[float(x), float(y)] for x, y in self.start_zone],
            "end_zone": [[float(x), float(y)] for x, y in self.end_zone],
            "clearance_out_mm": self.clearance_out_mm,
            "clearance_ret_mm": self.clearance_ret_mm,
            "photo_range_mm": self.photo_range_mm,
            "strategy": self.strategy,
        }


def _zone(params, key, shape):
    if params.get(key) is None:
        raise InputError("Draw the start docking zone polygon." if key == "start_zone"
                         else "Draw the end docking zone polygon.")
    points = polygon_vertices(params.get(key), shape)
    return tuple((float(x), float(y)) for x, y in points)


def read_spec(params, shape):
    params = mapping(params, "Patrol parameters")
    return PatrolSpec(
        start_zone=_zone(params, "start_zone", shape),
        end_zone=_zone(params, "end_zone", shape),
        clearance_out_mm=value_range(params.get("clearance_out_mm", 0.05), "Outbound edge clearance (mm)", 0, 150),
        clearance_ret_mm=value_range(params.get("clearance_ret_mm", 0.07), "Return edge clearance (mm)", 0, 150),
        photo_range_mm=value_range(params.get("photo_range_mm", 0.06), "Photographed no-return range (mm)", 0, 150),
        strategy=member(params.get("strategy", "early_arrival"), STRATEGIES, "Dispatch strategy"),
    )


def dock_masks(spec, shape):
    start = polygon_mask(np.asarray(spec.start_zone), shape)
    end = polygon_mask(np.asarray(spec.end_zone), shape)
    if np.any(start & end):
        raise InputError("The two docking zones overlap.")
    return start, end, start | end


def _check_budget(count):
    if count > MAX_GRAPH_NODES:
        raise InputError("The walkable original area is too large for paired routing; "
                         "raise the edge clearances or shrink the docking zones.")


def _grid_arcs(mask, weights):
    """Directed 8-neighbour arcs; traversing into a pixel costs step × its weight."""
    height, width = mask.shape
    count = int(mask.sum())
    node_of = np.full(mask.size, -1, dtype=np.int32)
    node_of[mask.ravel()] = np.arange(count, dtype=np.int32)
    node_of = node_of.reshape(mask.shape)
    rows, cols, vals = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        ya = slice(max(0, -dy), height - max(0, dy))
        xa = slice(max(0, -dx), width - max(0, dx))
        yb = slice(max(0, dy), height - max(0, -dy))
        xb = slice(max(0, dx), width - max(0, -dx))
        pair = mask[ya, xa] & mask[yb, xb]
        if dy and dx:
            pair &= mask[ya, xb] & mask[yb, xa]
        if not pair.any():
            continue
        a = node_of[ya, xa][pair]
        b = node_of[yb, xb][pair]
        step = math.hypot(dy, dx)
        rows.append(np.concatenate([a, b]))
        cols.append(np.concatenate([b, a]))
        vals.append(np.concatenate([step * weights[yb, xb][pair], step * weights[ya, xa][pair]]))
    if not rows:
        empty = np.empty(0, dtype=np.int32)
        return node_of, empty, empty, np.empty(0, dtype=float)
    return node_of, np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)


def _pixels_of(mask):
    return np.flatnonzero(mask.ravel())


def _to_pixels(mask, nodes):
    flat = _pixels_of(mask)[np.asarray(nodes, dtype=np.int64)]
    ys, xs = np.unravel_index(flat, mask.shape)
    return list(zip(ys.tolist(), xs.tolist()))


def _shortest_track(mask, weights, sources, targets):
    """Shortest sources→targets track; returns (pixel list, cost) or (None, None)."""
    count = int(mask.sum())
    _check_budget(count)
    node_of, rows, cols, vals = _grid_arcs(mask, weights)
    s_nodes = node_of[sources]
    s_nodes = s_nodes[s_nodes >= 0]
    t_nodes = node_of[targets]
    t_nodes = t_nodes[t_nodes >= 0]
    if not len(s_nodes) or not len(t_nodes):
        return None, None
    source, sink = count, count + 1
    rows = np.concatenate([rows, np.full(len(s_nodes), source, np.int32), t_nodes])
    cols = np.concatenate([cols, s_nodes, np.full(len(t_nodes), sink, np.int32)])
    vals = np.concatenate([vals, np.zeros(len(s_nodes) + len(t_nodes))])
    graph = csr_matrix((vals, (rows, cols)), shape=(count + 2, count + 2))
    dist, pred = dijkstra(graph, directed=True, indices=source, return_predecessors=True)
    if not np.isfinite(dist[sink]):
        return None, None
    path = []
    node = sink
    while node != source:
        node = pred[node]
        if node < 0:
            return None, None
        if node < count:
            path.append(int(node))
    path.reverse()
    return _to_pixels(mask, path), float(dist[sink])


def _disjoint_pair(mask, weights, sources, targets):
    """Minimum-cost pair of vertex-disjoint tracks; dock pixels stay shareable."""
    count = int(mask.sum())
    _check_budget(count)
    node_of, rows, cols, vals = _grid_arcs(mask, weights)
    s_nodes = node_of[sources]
    s_nodes = s_nodes[s_nodes >= 0]
    t_nodes = node_of[targets]
    t_nodes = t_nodes[t_nodes >= 0]
    if not len(s_nodes) or not len(t_nodes):
        return None
    shared = (sources | targets).ravel()[mask.ravel()]
    nonsplit = np.arange(count, dtype=np.int64) + (np.cumsum(~shared) - ~shared)
    in_id = nonsplit
    out_id = nonsplit + np.where(shared, 0, 1)
    total = int(count + np.count_nonzero(~shared))
    source, sink = total, total + 1
    arc_u = [out_id[rows], in_id[~shared]]
    arc_v = [in_id[cols], out_id[~shared]]
    arc_c = [vals, np.zeros(int((~shared).sum()))]
    arc_u.append(np.full(len(s_nodes), source, np.int64))
    arc_v.append(in_id[s_nodes])
    arc_c.append(np.zeros(len(s_nodes)))
    arc_u.append(out_id[t_nodes])
    arc_v.append(np.full(len(t_nodes), sink, np.int64))
    arc_c.append(np.zeros(len(t_nodes)))
    arc_u = np.concatenate(arc_u)
    arc_v = np.concatenate(arc_v)
    arc_c = np.concatenate(arc_c)
    width = total + 2
    graph = csr_matrix((arc_c, (arc_u, arc_v)), shape=(width, width))
    dist1, pred1 = dijkstra(graph, directed=True, indices=source, return_predecessors=True)
    if not np.isfinite(dist1[sink]):
        return None
    first = []
    node = sink
    while node != source:
        prev = int(pred1[node])
        if prev < 0:
            return None
        first.append((prev, int(node)))
        node = prev
    used = {u * width + v for u, v in first}
    forward_key = arc_u * width + arc_v
    reverse_key = arc_v * width + arc_u
    on_first = np.isin(forward_key, list(used))
    blocked = on_first | np.isin(reverse_key, list(used))
    res_u = np.concatenate([arc_u[~blocked], arc_v[on_first]])
    res_v = np.concatenate([arc_v[~blocked], arc_u[on_first]])
    res_c = np.concatenate([arc_c[~blocked], -arc_c[on_first]])
    potential = np.where(np.isfinite(dist1), dist1, 0.0)
    reduced = res_c + potential[res_u] - potential[res_v]
    reduced = np.where(reduced < 0, 0.0, reduced)
    residual = csr_matrix((reduced, (res_u, res_v)), shape=(width, width))
    dist2, pred2 = dijkstra(residual, directed=True, indices=source, return_predecessors=True)
    if not np.isfinite(dist2[sink]):
        return None
    flow = Counter(first)
    node = sink
    while node != source:
        prev = int(pred2[node])
        if prev < 0:
            return None
        if (int(node) * width + prev) in used:
            flow[(int(node), prev)] -= 1
        else:
            flow[(prev, int(node))] += 1
        node = prev
    adjacency = {}
    for (u, v), amount in flow.items():
        for _ in range(amount):
            adjacency.setdefault(u, []).append(v)
    pixel_of = np.full(width, -1, dtype=np.int64)
    pixel_of[in_id] = np.arange(count, dtype=np.int64)
    pixel_of[out_id] = np.arange(count, dtype=np.int64)
    tracks = []
    while adjacency.get(source):
        nodes = [source]
        while nodes[-1] != sink:
            if not adjacency.get(nodes[-1]) or len(nodes) > width:
                return None
            nodes.append(adjacency[nodes[-1]].pop())
        sequence = [pixel_of[g] for g in nodes]
        sequence = [p for p in sequence if p >= 0]
        collapsed = sequence[:1] + [p for p, q in zip(sequence[1:], sequence) if p != q]
        tracks.append(_to_pixels(mask, collapsed))
    if len(tracks) != 2:
        return None
    return tracks


def _track_mask(shape, pixels):
    mask = np.zeros(shape, dtype=bool)
    if pixels:
        ys, xs = zip(*pixels)
        mask[np.asarray(ys), np.asarray(xs)] = True
    return mask


def _path_cost(pixels, weights):
    total = 0.0
    for (y0, x0), (y1, x1) in zip(pixels, pixels[1:]):
        total += math.hypot(y1 - y0, x1 - x0) * weights[y1, x1]
    return total


def _track_length(pixels, mm):
    length = sum(math.hypot(y1 - y0, x1 - x0) for (y0, x0), (y1, x1) in zip(pixels, pixels[1:]))
    return length * mm


def footprint_of(track_mask, range_px):
    if range_px <= 0:
        return track_mask.copy()
    return distance_transform_edt(~track_mask) <= range_px


def _forbidden(track_mask, range_px, dock):
    return footprint_of(track_mask, range_px) & ~dock


def _separation_ok(out_mask, ret_mask, range_px, dock):
    outside = ret_mask & ~dock
    if not outside.any():
        return True
    dist = distance_transform_edt(~out_mask)
    return float(dist[outside].min()) > range_px


def _pair_tracks(mask_out, mask_ret, dock, w_out, w_ret, range_px, start_m, end_m, obj_out, obj_ret):
    shape = mask_out.shape

    def objective(out, ret):
        return obj_out * _path_cost(out, w_out) + obj_ret * _path_cost(ret, w_ret)

    seeds = []
    bound = None
    shared = mask_out & mask_ret
    pair = _disjoint_pair(shared, obj_out * w_out + obj_ret * w_ret, start_m & shared, end_m & shared)
    if pair:
        first, second = pair
        joint = min(((first, second), (second, first)), key=lambda option: objective(*option))
        bound = objective(*joint)
        seeds.append(joint)
    greedy, _ = _shortest_track(mask_out, w_out, start_m, end_m)
    if greedy is None and not seeds:
        return None
    if greedy is not None:
        seeds.append((greedy, None))
    homeward, _ = _shortest_track(mask_ret, w_ret, end_m, start_m)
    if homeward is not None:
        # Seed the opposite basin too: the return picks first, the outbound detours.
        allowed = mask_out & ~_forbidden(_track_mask(shape, homeward), range_px, dock)
        detoured, _ = _shortest_track(allowed, w_out, start_m, end_m)
        seeds.append((detoured, homeward))
    best = None
    for seed_out, seed_ret in seeds:
        if bound is not None and best is not None and best[0] <= bound * 1.02:
            break
        out, ret = seed_out, seed_ret
        penalty = np.zeros(shape)
        stale = 0
        for _ in range(SEARCH_ROUNDS):
            if out is None:
                out, _ = _shortest_track(mask_out, w_out + penalty, start_m, end_m)
                if out is None:
                    break
            if ret is not None and not _separation_ok(_track_mask(shape, out), _track_mask(shape, ret), range_px, dock):
                ret = None
            if ret is None:
                allowed = mask_ret & ~_forbidden(_track_mask(shape, out), range_px, dock)
                ret, _ = _shortest_track(allowed, w_ret, end_m, start_m)
                if ret is None:
                    penalty[_track_mask(shape, out) & ~dock] += BLOCK_PENALTY
                    out = None
                    continue
            score = objective(out, ret)
            if best is None or score < best[0] - 1e-9:
                best = (score, out, ret)
                stale = 0
            else:
                stale += 1
            if stale >= STALE_LIMIT:
                break
            allowed_out = mask_out & ~_forbidden(_track_mask(shape, ret), range_px, dock)
            improved, _ = _shortest_track(allowed_out, w_out + penalty, start_m, end_m)
            if improved is None:
                break
            out = improved
            score = objective(out, ret)
            if score < best[0] - 1e-9:
                best = (score, out, ret)
                stale = 0
            allowed_ret = mask_ret & ~_forbidden(_track_mask(shape, out), range_px, dock)
            rerouted, _ = _shortest_track(allowed_ret, w_ret, end_m, start_m)
            if rerouted is None:
                penalty[_track_mask(shape, out) & ~dock] += BLOCK_PENALTY
                ret = None
                continue
            ret = rerouted
            score = objective(out, ret)
            if score < best[0] - 1e-9:
                best = (score, out, ret)
                stale = 0
            penalty[_track_mask(shape, out) & ~dock] += EXPLORE_PENALTY
    return best


def _return_weights(spec, margin, mm):
    if spec.strategy != "loaded_return":
        return np.ones(margin.shape)
    reference = max(spec.clearance_ret_mm, mm)
    return 1.0 + reference / np.maximum(margin, 0.5 * mm)


def _geometry(pixels, limit=GEOMETRY_LIMIT):
    points = [[int(x), int(y)] for y, x in pixels]
    if len(points) > limit:
        keep = np.linspace(0, len(points) - 1, limit).round().astype(int)
        points = [points[i] for i in keep]
    return points


def _track_report(pixels, weights, margin, mm):
    ys, xs = zip(*pixels)
    clearance = margin[np.asarray(ys), np.asarray(xs)]
    return {
        "geometry": _geometry(pixels),
        "pixels": len(pixels),
        "length_mm": rounded(_track_length(pixels, mm), 3),
        "cost_mm": rounded(_path_cost(pixels, weights) * mm, 3),
        "min_clearance_mm": rounded(clearance.min(), 3),
    }


def plan_with_spec(frame, spec):
    mm = frame.metadata.mm_per_pixel
    margin = distance_to_invalid(frame.valid, mm)
    start_m, end_m, dock = dock_masks(spec, frame.shape)
    mask_out = (frame.valid & (margin >= spec.clearance_out_mm)) | (dock & frame.valid)
    mask_ret = (frame.valid & (margin >= spec.clearance_ret_mm)) | (dock & frame.valid)
    for label, zone in (("start", start_m), ("end", end_m)):
        if not (zone & mask_out).any() or not (zone & mask_ret).any():
            raise InputError(f"The {label} docking zone has no measured pixels usable in both directions.")
    w_out = np.ones(frame.shape)
    w_ret = _return_weights(spec, margin, mm)
    range_px = spec.photo_range_mm / mm
    obj_out, obj_ret = OBJECTIVE_WEIGHTS[spec.strategy]
    found = _pair_tracks(mask_out, mask_ret, dock, w_out, w_ret, range_px, start_m, end_m, obj_out, obj_ret)
    if found is None:
        raise InputError("No separated round-trip pair connects the docking zones on the measured "
                         "support; widen the zones, lower the clearances or range, or re-photograph.")
    score, out, ret = found
    out_mask = _track_mask(frame.shape, out)
    ret_mask = _track_mask(frame.shape, ret)
    if not _separation_ok(out_mask, ret_mask, range_px, dock):
        raise InputError("No separated round-trip pair connects the docking zones on the measured "
                         "support; widen the zones, lower the clearances or range, or re-photograph.")
    footprint = footprint_of(out_mask, range_px)
    outside = ret_mask & ~dock
    separation = float(distance_transform_edt(~out_mask)[outside].min()) * mm if outside.any() else None
    outbound = _track_report(out, w_out, margin, mm)
    homeward = _track_report(ret, w_ret, margin, mm)
    report = {
        "title": "Round-trip patrol pairing",
        "strategy": spec.strategy,
        "unit": "mm",
        "default_layer": "outbound",
        "annotation": {"start_zone": [list(p) for p in spec.start_zone],
                       "end_zone": [list(p) for p in spec.end_zone]},
        "statistics": {
            "paired": True,
            "strategy": spec.strategy,
            "outbound_length_mm": outbound["length_mm"],
            "return_length_mm": homeward["length_mm"],
            "outbound_cost_mm": outbound["cost_mm"],
            "return_cost_mm": homeward["cost_mm"],
            "pair_objective_mm": rounded(score * mm, 3),
            "outbound_min_clearance_mm": outbound["min_clearance_mm"],
            "return_min_clearance_mm": homeward["min_clearance_mm"],
            "separation_mm": rounded(separation, 3) if separation is not None else None,
            "required_separation_mm": spec.photo_range_mm,
            "footprint_pixels": int(footprint.sum()),
            "footprint_area_mm2": rounded(footprint.sum() * mm * mm, 3),
            "walkable_outbound_pixels": int(mask_out.sum()),
            "walkable_return_pixels": int(mask_ret.sum()),
        },
        "outbound": outbound,
        "return": homeward,
        "separation": {
            "achieved_mm": rounded(separation, 3) if separation is not None else None,
            "required_mm": spec.photo_range_mm,
            "applies_outside_docks": True,
        },
        "photographed_footprint": {
            "pixels": int(footprint.sum()),
            "area_mm2": rounded(footprint.sum() * mm * mm, 3),
            "range_mm": spec.photo_range_mm,
        },
        "legend": "One dispatched pair measured only on the original-image support. The return keeps "
                  "out of the outbound photographed swath outside the shared docking zones.",
    }
    arrays = {
        "main": np.where(frame.valid, margin, np.nan),
        "support": frame.valid,
        "outbound": out_mask,
        "homeward": ret_mask,
        "footprint": footprint,
        "docks": dock,
    }
    return report, arrays


def plan_roundtrip(frame, params):
    return plan_with_spec(frame, read_spec(params, frame.shape))


def rasterize_line(shape, points):
    mask = np.zeros(shape, dtype=bool)
    height, width = shape
    for a, b in zip(points[:-1], points[1:]):
        steps = int(math.ceil(max(abs(b[0] - a[0]), abs(b[1] - a[1])) * 2)) + 1
        t = np.linspace(0.0, 1.0, steps + 1)
        xs = np.rint(a[0] + (b[0] - a[0]) * t).astype(int)
        ys = np.rint(a[1] + (b[1] - a[1]) * t).astype(int)
        np.clip(xs, 0, width - 1, out=xs)
        np.clip(ys, 0, height - 1, out=ys)
        mask[ys, xs] = True
    return mask


def walked_deviation(walked_mask, planned_mask, mm):
    if not walked_mask.any() or not planned_mask.any():
        return None
    dist = distance_transform_edt(~planned_mask) * mm
    values = dist[walked_mask]
    return {"mean_mm": rounded(values.mean(), 3), "max_mm": rounded(values.max(), 3)}


def pack_footprint(footprint, walked):
    output = BytesIO()
    np.savez_compressed(output, footprint=np.asarray(footprint, dtype=bool),
                        walked=np.asarray(walked, dtype=bool))
    return output.getvalue()


def unpack_footprint(data):
    try:
        with np.load(BytesIO(data), allow_pickle=False) as stored:
            if set(stored.files) != {"footprint", "walked"}:
                raise OSError("The photographed footprint record has unexpected planes.")
            footprint, walked = stored["footprint"], stored["walked"]
    except (ValueError, KeyError, OSError) as exc:
        raise OSError("The photographed footprint record is unreadable.") from exc
    if footprint.dtype != bool or walked.dtype != bool or footprint.shape != walked.shape:
        raise OSError("The photographed footprint record is inconsistent.")
    return {"footprint": footprint, "walked": walked}


def evaluate_return(frame, spec, footprint, planned_mask, planned_summary):
    mm = frame.metadata.mm_per_pixel
    margin = distance_to_invalid(frame.valid, mm)
    start_m, end_m, dock = dock_masks(spec, frame.shape)
    mask_ret = (frame.valid & (margin >= spec.clearance_ret_mm)) | (dock & frame.valid)
    allowed = mask_ret & ~(footprint & ~dock)
    outside = planned_mask & ~dock
    blocked = outside & ~allowed
    count = int(blocked.sum())
    ys, xs = np.nonzero(blocked)
    check = {
        "track_pixels_outside_docks": int(outside.sum()),
        "blocked_pixels": count,
        "blocked_samples": [[int(xs[i]), int(ys[i])] for i in range(min(12, count))],
        "min_clearance_mm": rounded(margin[planned_mask].min(), 3) if planned_mask.any() else None,
    }
    footprint_stats = {"pixels": int(footprint.sum()), "area_mm2": rounded(footprint.sum() * mm * mm, 3)}
    if count == 0:
        return {
            "decision": "as_planned",
            "planned_return_check": check,
            "return_track": {
                "geometry": planned_summary["geometry"],
                "length_mm": planned_summary["length_mm"],
                "cost_mm": planned_summary["cost_mm"],
                "min_clearance_mm": check["min_clearance_mm"],
            },
            "photographed_footprint": footprint_stats,
            "message": "The planned return track remains passable on the new original support "
                       "outside the photographed footprint.",
        }, "return_ready"
    w_ret = _return_weights(spec, margin, mm)
    pixels, cost = _shortest_track(allowed, w_ret, end_m, start_m)
    if pixels is None:
        return {
            "decision": "awaiting_retake",
            "planned_return_check": check,
            "return_track": None,
            "photographed_footprint": footprint_stats,
            "message": "No return route remains on the new support outside the photographed "
                       "footprint; wait for a re-photograph of the section.",
        }, "awaiting_retake"
    track = _track_report(pixels, w_ret, margin, mm)
    return {
        "decision": "rerouted",
        "planned_return_check": check,
        "return_track": track,
        "photographed_footprint": footprint_stats,
        "message": "The planned return track is blocked on the new support; the dispatched "
                   "alternative keeps clear of the photographed footprint.",
    }, "return_ready"

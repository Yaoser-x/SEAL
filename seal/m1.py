"""Causal geometry refinement of the admitted SEAL box stream."""

from dataclasses import dataclass
from functools import cache
from math import sqrt

import numpy as np
import shapely

from .online import corners, project
from .protocol import DT
from .seal_v5 import MAX_AGE, PHYS_ACCEL_MPS2, RAYLEIGH_MEDIAN

SUPPORT_IOU = 0.50


@dataclass(frozen=True)
class Cluster:
    boxes: np.ndarray
    source: np.ndarray
    variance: np.ndarray
    overlap: np.ndarray

    @property
    def weights(self):
        return np.maximum(self.boxes[:, 7], 0.0) ** 2 / self.variance


@cache
def frozen_policy():
    from .seal_v6_1 import Geometry

    return Geometry(fields=6, yaw=True, trigger="all", use_range=False)


def _permissions(active, arrays, name):
    result = np.ones(sum(map(len, arrays)), dtype=bool)
    offset = len(arrays[0])
    for diag, array in zip(active, arrays[1:], strict=True):
        count = len(array)
        if name in diag:
            mask = np.asarray(diag[name], dtype=bool)
            if mask.shape != (count,):
                raise ValueError(f"{name} must align with the admitted source boxes")
            result[offset : offset + count] = mask
        offset += count
    return result


def _trace(ctx, use_permissions):
    """Frozen NMS and support selection, with optional directional evidence permissions."""
    policy = frozen_policy()
    active = [row for row in ctx.audit.values() if row["state"] != "isolate"]
    raw_var, repair_var, age_var = [0.0], [0.0], [0.0]
    for row, boxes in zip(active, ctx.accepted, strict=True):
        quality = row["repair_quality"]
        residual = row["alignment_m"]
        age = min(MAX_AGE, DT * (ctx.tick - row["sample"]))
        repair = (
            quality["current_residual"]
            * row["sigma"]
            * np.median(boxes[:, 5])
            / RAYLEIGH_MEDIAN
            if quality and len(boxes)
            else 0.0
        )
        raw_var.append(0.0 if quality else np.inf if residual is None else residual**2)
        repair_var.append(repair**2)
        age_var.append((PHYS_ACCEL_MPS2 * age**2 / 2) ** 2)

    arrays = (ctx.ego, *ctx.accepted)
    source = np.repeat(np.arange(len(arrays)), [len(a) for a in arrays])
    world = np.concatenate(arrays)
    boxes = project(world, ctx.pose, inverse=True)
    points = corners(boxes)
    zlo, zhi = boxes[:, 2] - boxes[:, 3] / 2, boxes[:, 2] + boxes[:, 3] / 2
    inside = np.all((points >= [-140, -40]) & (points <= [140, 40]), axis=(1, 2))
    inside &= (zlo >= -3) & (zhi <= 1)
    if use_permissions:
        suppress = _permissions(active, arrays, "suppress_mask")[inside]
        refine = _permissions(active, arrays, "refine_mask")[inside]
    else:
        suppress = refine = np.ones(np.count_nonzero(inside), dtype=bool)
    boxes, points, source = boxes[inside], points[inside], source[inside]
    raw, loto, age = (np.asarray(v)[source] for v in (raw_var, repair_var, age_var))
    detector_scale = (
        next(iter(ctx.audit.values()))["sigma"] / sqrt(2) if active else 1.0
    )
    det_var = (detector_scale * boxes[:, 5]) ** 2
    scores = np.maximum(boxes[:, 7], 0.0) ** 2
    local_var = det_var
    if policy.use_range:
        sensor_xy = np.asarray([ctx.pose[:2], *(row["sensor_xy"] for row in active)])
        delta = world[inside, :2] - sensor_xy[source]
        local_var = det_var + detector_scale**2 * np.sum(delta**2, axis=1)

    order = np.argsort(-boxes[:, 7], kind="stable")
    polygons = shapely.polygons(points)
    area = shapely.area(polygons)
    low, high = points.min(axis=1), points.max(axis=1)
    result = []
    while len(order):
        winner, rest = order[0], order[1:]
        bbox = np.all((high[rest] >= low[winner]) & (low[rest] <= high[winner]), axis=1)
        neighbors = rest[bbox]
        support, overlap = neighbors[:0], np.empty(0)
        if len(neighbors):
            inter = shapely.area(
                shapely.intersection(polygons[winner], polygons[neighbors])
            )
            union = area[winner] + area[neighbors] - inter
            bbox[bbox] = (inter > ctx.nms * union) & suppress[winner]
            if refine[winner]:
                strong = (inter >= SUPPORT_IOU * union) & refine[neighbors]
                if source[winner] == 0:
                    strong &= (source[neighbors] != 0) & np.isfinite(raw[neighbors])
                else:
                    strong &= (source[neighbors] == 0) & np.isfinite(raw[winner])
                support = neighbors[strong]
                overlap = inter[strong] / union[strong]
        members, overlap = np.r_[winner, support], np.r_[1.0, overlap]
        if len(support):
            _, first = np.unique(source[members], return_index=True)
            first.sort()
            members, overlap = members[first], overlap[first]
            ego_index = members[source[members] == 0][0]
            pair_floor = det_var[members] + det_var[ego_index]
            excess = (
                np.maximum(0.0, raw[members] - pair_floor)
                + loto[members]
                + age[members]
            )
            if policy.trigger == "uncertainty":
                use = (source[members] == 0) | (excess > 0)
            elif policy.trigger == "uncertainty-or-ego":
                use = (
                    (source[members] == 0)
                    | (excess > 0)
                    | (scores[ego_index] >= scores[members])
                )
            else:
                use = np.ones(len(members), dtype=bool)
            if use[0]:
                used = members[use]
                result.append(
                    Cluster(
                        boxes[used],
                        source[used],
                        local_var[used] + excess[use],
                        overlap[use],
                    )
                )
            else:
                result.append(
                    Cluster(
                        boxes[winner : winner + 1],
                        source[winner : winner + 1],
                        local_var[winner : winner + 1],
                        overlap[:1],
                    )
                )
        else:
            result.append(
                Cluster(
                    boxes[winner : winner + 1],
                    source[winner : winner + 1],
                    local_var[winner : winner + 1],
                    overlap,
                )
            )
        order = rest[~bbox]
    return tuple(result)


def clusters(ctx, *, use_permissions=False):
    key = ("m1.clusters", use_permissions)
    signature = (ctx.tick, ctx.nms, ctx.pose, ctx.ego, ctx.accepted, ctx.audit)
    found = ctx.cache.get(key)
    if found:
        original, value = found
        if signature[:2] == original[:2] and all(
            a is b for a, b in zip(signature[2:], original[2:])
        ):
            return value
    value = _trace(ctx, use_permissions)
    ctx.cache[key] = (signature, value)
    return value


def axial_difference(yaw, reference):
    return (yaw - reference + np.pi / 2) % np.pi - np.pi / 2


def _average(cluster, weights):
    winner = cluster.boxes[0]
    if len(cluster.boxes) < 2 or not weights.sum():
        return winner
    policy = frozen_policy()
    result = winner.copy()
    result[: policy.fields] = np.average(
        cluster.boxes[:, : policy.fields], weights=weights, axis=0
    )
    if policy.yaw:
        angle = cluster.boxes[:, 6] - winner[6]
        result[6] += np.angle(np.sum(weights * np.exp(2j * angle))) / 2
    return result


def fuse(ctx, *, variant, use_permissions=False):
    if variant not in ("winner", "wbf"):
        raise ValueError(variant)
    result = []
    for cluster in clusters(ctx, use_permissions=use_permissions):
        winner = cluster.boxes[0]
        box = (
            winner
            if len(cluster.boxes) < 2 or variant == "winner"
            else _average(cluster, np.maximum(cluster.boxes[:, 7], 0.0) ** 2)
        )
        result.append(box)
    return np.asarray(result).reshape(-1, 8)

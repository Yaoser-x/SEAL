"""Geometry, causal tracking, and per-source cross-fitted pose and motion tests."""

from dataclasses import dataclass

import numpy as np
import shapely
from scipy.optimize import linear_sum_assignment

EMPTY = np.empty((0, 8), dtype=float)
FOOTPRINT = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]], dtype=float) / 2


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def project(boxes, pose, inverse=False):
    """OpenCOOD LiDAR pose order is x, y, z, roll, yaw, pitch in degrees."""
    x, y, z, roll, yaw, pitch = pose
    r, a, p = np.deg2rad([roll, yaw, pitch])
    cy, sy, cp, sp, cr, sr = (
        np.cos(a),
        np.sin(a),
        np.cos(p),
        np.sin(p),
        np.cos(r),
        np.sin(r),
    )
    tfm = np.array(
        [
            [cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
            [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
            [sp, -cp * sr, cp * cr],
        ]
    )
    out = boxes.copy()
    origin = np.array([x, y, z])
    if inverse:
        out[:, :3] = (boxes[:, :3] - origin) @ tfm
        out[:, 6] -= a
    else:
        out[:, :3] = boxes[:, :3] @ tfm.T + origin
        out[:, 6] += a
    return out


def corners(boxes):
    a = boxes[:, 6]
    c, s = np.cos(a), np.sin(a)
    local = FOOTPRINT[None] * boxes[:, None, [5, 4]]
    x, y = local[:, :, 0], local[:, :, 1]
    return (
        np.stack(
            (x * c[:, None] - y * s[:, None], x * s[:, None] + y * c[:, None]), axis=2
        )
        + boxes[:, None, :2]
    )


def fuse(ego_pose, arrays, nms):
    boxes = project(np.concatenate(arrays), ego_pose, inverse=True)
    points = corners(boxes)
    zlo, zhi = boxes[:, 2] - boxes[:, 3] / 2, boxes[:, 2] + boxes[:, 3] / 2
    inside = np.all((points >= [-140, -40]) & (points <= [140, 40]), axis=(1, 2))
    boxes, points = (
        boxes[inside & (zlo >= -3) & (zhi <= 1)],
        points[inside & (zlo >= -3) & (zhi <= 1)],
    )
    order = np.argsort(-boxes[:, 7], kind="stable")
    polygons = shapely.polygons(points)
    area = shapely.area(polygons)
    mins, maxs = points.min(axis=1), points.max(axis=1)
    keep = []
    while len(order):
        winner, rest = order[0], order[1:]
        keep.append(winner)
        may = np.all(
            (maxs[rest] >= mins[winner]) & (mins[rest] <= maxs[winner]), axis=1
        )
        conflicts = rest[may]
        if len(conflicts):
            inter = shapely.area(
                shapely.intersection(polygons[winner], polygons[conflicts])
            )
            may[may] = inter > nms * (area[winner] + area[conflicts] - inter)
        order = rest[~may]
    return boxes[keep]


def pair(a, b, gate):
    if not len(a) or not len(b):
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    dist = np.linalg.norm(a[:, None, :2] - b[None, :, :2], axis=2)
    size = np.abs(a[:, None, 4:6] - b[None, :, 4:6]).sum(axis=2)
    heading = np.abs(np.sin(a[:, None, 6] - b[None, :, 6]))
    valid = (dist <= gate) & (size < 3) & (heading < 0.71)
    ai, bi = linear_sum_assignment(
        np.where(valid, dist + 0.25 * size + 0.5 * heading, 1e5)
    )
    return ai[valid[ai, bi]], bi[valid[ai, bi]]


class Tracker:
    def __init__(self):
        self.last = {}
        self.next_id = 0

    def update(self, tick, boxes):
        self.last = {
            key: history
            for key, history in self.last.items()
            if tick - history[-1][0] <= 4
        }
        keys = list(self.last)
        predicted = np.asarray([self.last[key][-1][1] for key in keys]).reshape(-1, 8)
        for i, key in enumerate(keys):
            history = self.last[key]
            predicted[i, :2] += self.velocity(history) * (0.1 * (tick - history[-1][0]))
        old, new = pair(predicted, boxes, gate=3)
        match = {j: keys[i] for i, j in zip(old, new)}
        ids = np.empty(len(boxes), dtype=int)
        speed = np.zeros((len(boxes), 2))
        for j, box in enumerate(boxes):
            key = match.get(j)
            if key is None:
                key = self.next_id
                self.next_id += 1
                self.last[key] = []
            history = self.last[key]
            history.append((tick, box))
            history[:] = history[-5:]
            ids[j] = key
            speed[j] = self.velocity(history)
        return ids, speed

    @staticmethod
    def velocity(history):
        if len(history) < 2:
            return np.zeros(2)
        ticks = np.array([t for t, _ in history], dtype=float)
        loc = np.stack([b[:2] for _, b in history])
        vel = np.median(np.diff(loc, axis=0) / (0.1 * np.diff(ticks)[:, None]), axis=0)
        return vel * min(1.0, 23.0 / max(np.linalg.norm(vel), 1e-6))


@dataclass
class Packet:
    source: str
    sample: int
    arrival_ms: int
    pose: np.ndarray
    local: np.ndarray
    key: int


@dataclass
class View:
    packet: Packet
    boxes: np.ndarray
    speed: np.ndarray
    prior: list

    def extrapolate(self, tick, scale=1.0, boxes=None, speed=None):
        boxes = self.boxes if boxes is None else boxes
        speed = self.speed if speed is None else speed
        moved = boxes.copy()
        moved[:, :2] += speed * (0.1 * (tick - self.packet.sample) * scale)
        return moved


def from_history(history, tick, clean_pose=None):
    if not history:
        return None
    tracker = Tracker()
    sequence = []
    for packet in sorted(history.values(), key=lambda p: p.sample):
        if packet.sample < tick - 10:
            continue
        pose = clean_pose[packet.key] if clean_pose is not None else packet.pose
        boxes = project(packet.local, pose)
        _, speeds = tracker.update(packet.sample, boxes)
        sequence.append((packet, boxes, speeds))
    if not sequence:
        return None
    packet, boxes, speed = sequence[-1]
    if tick - packet.sample > 4:
        return None
    return View(packet, boxes, speed, sequence)


def ego_guard(ego, peer, threshold):
    a, b = pair(ego, peer, 2.5)
    if len(a) < 3:
        return False
    return (
        float(np.median(np.linalg.norm(ego[a, :2] - peer[b, :2], axis=1))) <= threshold
    )


def apply_pose(boxes, origin, move):
    moved = boxes.copy()
    moved[:, :2] = (boxes[:, :2] - origin) @ rotation(move[2]).T + origin + move[:2]
    moved[:, 6] += move[2]
    return moved


def rigid_fit(x, y, origin, tracks):
    # IRLS on the linearized SE(2) residual, with equal total weight per track.
    offsets = x - origin
    count = len(x)
    A = np.zeros((count, 2, 3))
    A[:, 0, 0] = A[:, 1, 1] = 1
    A[:, 0, 2], A[:, 1, 2] = -offsets[:, 1], offsets[:, 0]
    diff = y - x
    _, reverse, repeats = np.unique(tracks, return_inverse=True, return_counts=True)
    weight = 1 / repeats[reverse]
    correction = np.zeros(3)
    for _ in range(4):
        resid = np.linalg.norm(diff - A @ correction, axis=1)
        scale = np.sqrt(weight * np.minimum(1.0, 0.55 / np.maximum(resid, 1e-5)))
        solve, _, rank, _ = np.linalg.lstsq(
            (A * scale[:, None, None]).reshape(-1, 3),
            (diff * scale[:, None]).ravel(),
            rcond=None,
        )
        if rank != 3:
            return None
        correction = solve
    if abs(correction[2]) > np.deg2rad(8) or np.linalg.norm(correction[:2]) > 2.5:
        return None
    return correction


def grouped_median(errors, tracks):
    return float(
        np.median([np.median(errors[tracks == track]) for track in np.unique(tracks)])
    )


def pose_and_age(view, tick, ego_history, threshold, improvement):
    origin = view.packet.pose[:2]
    observations = []
    for packet, boxes, speeds in view.prior:
        if packet.sample < view.packet.sample - 5:
            continue
        own, ids = ego_history[packet.sample]
        a, b = pair(own, boxes, 4.5)
        receive_tick = packet.arrival_ms // 100
        dst = {}
        if receive_tick > packet.sample:
            later, labels = ego_history[receive_tick]
            dst = dict(zip(labels, later[:, :2]))
        for ego_id, peer_id in zip(a, b):
            track = ids[ego_id]
            actual = dst[track] - own[ego_id, :2] if track in dst else None
            velocity_delta = speeds[peer_id] * (0.1 * (receive_tick - packet.sample))
            observations.append(
                (
                    track,
                    packet.sample,
                    boxes[peer_id, :2],
                    own[ego_id, :2],
                    velocity_delta,
                    actual,
                )
            )
    if not observations:
        return EMPTY, dict(state="isolated", reason="no_overlap", support=0)
    ids, times, peer, own, model, actual = map(
        np.asarray,
        zip(
            *[
                (i, t, x, y, m, g if g is not None else [np.nan, np.nan])
                for i, t, x, y, m, g in observations
            ]
        ),
    )
    unique = len(set(ids))
    diagnostic = dict(state="isolated", support=unique, frames=len(set(times)))
    folds = [ids % 2 == i for i in (0, 1)]
    if min(len(set(ids[fold])) for fold in folds) < 2 or diagnostic["frames"] < 2:
        return EMPTY, dict(diagnostic, reason="few_independent_tracks")
    before, after = [], []
    gains = []
    for test in folds:
        train = ~test
        base = grouped_median(np.linalg.norm(peer[test] - own[test], axis=1), ids[test])
        before.append(base)
        fit = rigid_fit(peer[train], own[train], origin, ids[train])
        if fit is None:
            after.append(float("inf"))
        else:
            moved = (peer[test] - origin) @ rotation(fit[2]).T + origin + fit[:2]
            after.append(
                grouped_median(np.linalg.norm(moved - own[test], axis=1), ids[test])
            )
            gains.append((base - after[-1]) / max(base, 1e-5))
    zero = np.zeros(3)
    if max(before) <= threshold:
        selected = zero
        state = "healthy"
    elif max(after) <= threshold and min(gains) >= improvement:
        selected = rigid_fit(peer, own, origin, ids)
        state = "corrected"
    else:
        selected = None
        state = "isolated"
    diagnostic.update(
        before=max(before), after=max(after) if np.isfinite(max(after)) else None
    )
    if selected is None:
        return EMPTY, dict(diagnostic, reason="held_out_pose_residual")
    boxes = apply_pose(view.boxes, origin, selected)
    latest_ego, _ = ego_history[view.packet.sample]
    if not ego_guard(latest_ego, boxes, threshold * 1.35):
        return EMPTY, dict(diagnostic, reason="latest_pose_residual")
    # Validation of the delay correction uses different ego object identities.
    model = model @ rotation(selected[2]).T
    valid = np.isfinite(actual[:, 0]) & (np.linalg.norm(model, axis=1) > 0.02)
    scale = 1.0
    if all(np.count_nonzero(valid & fold) >= 2 for fold in folds):
        candidates = (0.0, 0.5, 1.0)
        held = []
        for test in folds:
            fit_rows, test_rows = valid & ~test, valid & test
            best = min(
                candidates,
                key=lambda c: np.median(
                    np.linalg.norm(model[fit_rows] * c - actual[fit_rows], axis=1)
                ),
            )
            held.append(
                float(
                    np.median(
                        np.linalg.norm(
                            model[test_rows] * best - actual[test_rows], axis=1
                        )
                    )
                )
            )
        if max(held) > threshold + 0.15:
            scale = 0.0
        else:
            scale = min(
                candidates,
                key=lambda c: np.median(
                    np.linalg.norm(model[valid] * c - actual[valid], axis=1)
                ),
            )
        diagnostic["motion_cv_m"] = held
    diagnostic.update(state=state, shift=selected.tolist(), motion_scale=scale)
    return view.extrapolate(
        tick, scale, boxes=boxes, speed=view.speed @ rotation(selected[2]).T
    ), diagnostic

import numpy as np

from .m1 import axial_difference
from .online import pair, project

MAX_GAP_TICKS = 4
TRACK_GATE_M = 2.5
POSITION_SCALE = 0.25
SIZE_SCALE = 0.15
YAW_SCALE = np.deg2rad(15)
MIN_STREAK = 2
MAX_EGO_INNOVATION = 1.0
MIN_RELATIVE_ADVANTAGE = 0.15
FULL_RELATIVE_ADVANTAGE = 0.75


def innovation(boxes, reference):
    scale = np.maximum(0.2, POSITION_SCALE * reference[:, 4])
    position = np.linalg.norm(boxes[:, :2] - reference[:, :2], axis=1) / scale
    size = (
        np.linalg.norm(
            np.log(
                np.maximum(0.01, boxes[:, 4:6]) / np.maximum(0.01, reference[:, 4:6])
            ),
            axis=1,
        )
        / SIZE_SCALE
    )
    heading = axial_difference(boxes[:, 6], reference[:, 6]) / YAW_SCALE
    return np.sqrt(position**2 + size**2 + heading**2)


class EgoGeometry:
    def __init__(self):
        self.prev = None

    def step(self, tick, pose, ego, boxes, groups):
        velocity = np.zeros((len(ego), 2))
        streak = np.zeros(len(ego), dtype=int)
        predicted_for = ego.copy()
        ego_error = np.full(len(ego), np.inf)
        if self.prev is not None:
            old_tick, old, old_velocity, old_streak = self.prev
            gap = tick - old_tick
            if 0 < gap <= MAX_GAP_TICKS:
                predicted = old.copy()
                predicted[:, :2] += 0.1 * gap * old_velocity
                i, j = pair(predicted, ego, gate=TRACK_GATE_M)
                predicted_for[j] = predicted[i]
                ego_error[j] = innovation(ego[j], predicted[i])
                velocity[j] = (ego[j, :2] - old[i, :2]) / (0.1 * gap)
                streak[j] = np.where(
                    ego_error[j] <= MAX_EGO_INNOVATION, old_streak[i] + 1, 0
                )
        self.prev = tick, ego.copy(), velocity, streak
        eligible = np.flatnonzero(streak >= MIN_STREAK)
        result = boxes.copy()
        if not len(eligible):
            return result, 0

        indices, endpoints = [], []
        for index, group in enumerate(groups):
            if len(group.boxes) > 1:
                own = np.flatnonzero(group.source == 0)
                if len(own):
                    indices.append(index)
                    endpoints.append(group.boxes[own[0]])
        if not indices:
            return result, 0

        endpoints = np.asarray(endpoints)
        world_endpoints = project(endpoints, pose)
        # Each endpoint is a current ego detection, projected out and back by the
        # frozen cluster step. Use a tight match and keep axis/size ambiguity out.
        distance = np.linalg.norm(
            world_endpoints[:, None, :2] - ego[eligible, :2], axis=2
        )
        at = distance.argmin(axis=1)
        selected = eligible[at]
        matched = distance[np.arange(len(at)), at] < 1e-5
        matched &= innovation(world_endpoints, ego[selected]) < 1e-4
        indices = np.asarray(indices)[matched]
        endpoints, selected = endpoints[matched], selected[matched]
        wbf_world = project(boxes[indices], pose)
        wbf_error = innovation(wbf_world, predicted_for[selected])
        relative = (wbf_error - ego_error[selected]) / np.maximum(1.0, wbf_error)
        alpha = np.clip(
            (relative - MIN_RELATIVE_ADVANTAGE)
            / (FULL_RELATIVE_ADVANTAGE - MIN_RELATIVE_ADVANTAGE),
            0.0,
            1.0,
        )
        result[indices, :6] += alpha[:, None] * (endpoints[:, :6] - boxes[indices, :6])
        result[indices, 6] += alpha * axial_difference(
            endpoints[:, 6], boxes[indices, 6]
        )
        full = alpha == 1.0
        result[indices[full], :7] = endpoints[full, :7]
        return result, int(np.count_nonzero(alpha))

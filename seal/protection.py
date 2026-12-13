import numpy as np
import shapely

from .online import corners, pair
from .pipeline import Pipeline as ConfirmPath

MAX_GAP = 4
EGO_STABILITY = 0.45
STRONG_OVERLAP = 0.75
BLIND_BIRTH = 0.30
BLIND_TRACK = 0.25


def overlaps(left, right):
    a, b = map(lambda boxes: shapely.polygons(corners(boxes)), (left, right))
    inter = shapely.area(shapely.intersection(a[:, None], b[None, :]))
    return inter / np.maximum(
        1e-9, shapely.area(a)[:, None] + shapely.area(b)[None, :] - inter
    )


class Tracks:
    def __init__(self):
        self.previous = None

    def update(self, tick, world, sources, samples):
        quality = np.zeros(len(world))
        velocity = np.zeros((len(world), 2))
        if self.previous is not None:
            prior_tick, old, speed, old_sources, old_samples = self.previous
            gap = tick - prior_tick
            if 0 < gap <= MAX_GAP:
                dt = 0.1 * gap
                predicted = old.copy()
                predicted[:, :2] += speed * dt
                for source in set(sources):
                    lhs = np.flatnonzero(old_sources == source)
                    rhs = np.flatnonzero(sources == source)
                    if not len(lhs) or not len(rhs):
                        continue
                    i, j = pair(predicted[lhs], world[rhs], gate=2.5)
                    i, j = lhs[i], rhs[j]
                    err = np.linalg.norm(predicted[i, :2] - world[j, :2], axis=1)
                    width = np.maximum(0.2, 0.25 * world[j, 4])
                    shape = np.abs(
                        np.log(
                            np.maximum(0.01, old[i, 4:6])
                            / np.maximum(0.01, world[j, 4:6])
                        )
                    ).sum(axis=1)
                    fresh = samples[j] > old_samples[i]
                    quality[j] = old[i, 7] * fresh / (1 + (err / width) ** 2 + shape)
                    velocity[j] = np.where(
                        fresh[:, None], (world[j, :2] - old[i, :2]) / dt, speed[i]
                    )
        self.previous = tick, world, velocity, sources, samples
        return quality


class Receiver:
    def __init__(self, models, memory=True):
        self.path = ConfirmPath(memory, models)
        self.ego_tracks = Tracks()
        self.peer_tracks = Tracks()

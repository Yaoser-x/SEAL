import json
from importlib.resources import files

import numpy as np

from . import geometry, pipeline, protection
from .online import project
from .protection import (
    BLIND_BIRTH,
    BLIND_TRACK,
    EGO_STABILITY,
    STRONG_OVERLAP,
    overlaps,
)


def weights():
    return json.loads(
        files("seal").joinpath("weights.json").read_text(encoding="utf-8")
    )


class Receiver(protection.Receiver):
    def __init__(self, models=None, memory=True):
        super().__init__({"m2": weights() if models is None else models}, memory)
        self.geometry = geometry.EgoGeometry()
        self.rank = pipeline.Evidence()
        self.last = {}
        self.mobile = {}
        self.route = "base"

    def __call__(self, tick, pose, ego, history, views):
        path = self.path
        raw = pipeline.observation(path.core, tick, pose, ego, history, views)
        ctx = pipeline.protect_raw(
            raw, pipeline.with_decisions(raw, *path.filter.apply(raw))
        )
        ctx = pipeline.with_decisions(ctx, *path.policy.apply(ctx))
        boxes = pipeline.fuse(ctx, variant="wbf", use_permissions=True)
        groups = pipeline.clusters(ctx, use_permissions=True)
        ranked = self.rank.score(ctx, boxes)[0]
        # Remember reporting diversity across short arrival gaps. Require two
        # sources of motion evidence before treating a peer as moving.
        for v in views:
            key = v.packet.source
            self.last[key] = tick
            if len(v.prior) >= 3:
                poses = [a[0] for a in v.prior[-3:]]
                moving = all(
                    np.linalg.norm(b.pose[:2] - a.pose[:2])
                    > 0.05 * (b.sample - a.sample)
                    for a, b in zip(poses, poses[1:])
                )
                if moving:
                    self.mobile[key] = tick
        self.route = "base"
        if len(views) != 1 or sum(tick - t <= 4 for t in self.last.values()) != 1:
            return ranked, ctx.audit
        protected, n = self.geometry.step(tick, pose, ego, boxes, groups)
        if tick - self.mobile.get(views[0].packet.source, tick - 5) > 4:
            self.route = "geometry"
            if not n:
                return ranked, ctx.audit
            # Geometry changes never feed back into confirm's temporal ranking.
            lookup = {x[:7].tobytes(): y[:7] for x, y in zip(boxes, protected)}
            for row in ranked:
                row[:7] = lookup[row[:7].tobytes()]
            return ranked, ctx.audit
        self.route = "suppression"
        boxes = protected
        local = pipeline.fuse(pipeline.with_decisions(ctx, {}, ()), variant="winner")
        winners = np.asarray([g.boxes[0] for g in groups]).reshape(-1, 8)
        active = [
            (key, row["sample"])
            for key, row in ctx.audit.items()
            if row["state"] != "isolate"
        ]
        sources = np.array(
            [0 if g.source[0] == 0 else active[g.source[0] - 1][0] for g in groups],
            dtype=object,
        )
        samples = np.array(
            [tick if g.source[0] == 0 else active[g.source[0] - 1][1] for g in groups]
        )
        local_q = self.ego_tracks.update(
            tick,
            project(local, pose),
            np.zeros(len(local), int),
            np.full(len(local), tick),
        )
        q = self.peer_tracks.update(tick, project(winners, pose), sources, samples)
        local_iou = overlaps(local, winners)
        keep = np.ones(len(boxes), dtype=bool)
        restored = []
        for ego_index, box in enumerate(local):
            neighbors = np.flatnonzero((local_iou[ego_index] > ctx.nms) & keep)
            if not len(neighbors) or local_q[ego_index] < EGO_STABILITY:
                continue
            # Assign a winner to the ego box with which it overlaps most.
            neighbors = neighbors[
                np.argmax(local_iou[:, neighbors], axis=0) == ego_index
            ]
            if not len(neighbors):
                continue
            best = neighbors[np.argmax(local_iou[ego_index, neighbors])]
            if (
                local_iou[ego_index, best] >= STRONG_OVERLAP
                and len(groups[best].boxes) > 1
            ):
                keep[neighbors[neighbors != best]] = False
                continue
            keep[neighbors] = False
            restored.append(ego_index)

        blind = np.array([len(g.boxes) == 1 and g.source[0] != 0 for g in groups], bool)
        keep &= ~(blind & (boxes[:, 7] < BLIND_BIRTH) & (q < BLIND_TRACK))
        shared = np.array(
            [g.overlap[1:].max() if len(g.boxes) > 1 else 0.0 for g in groups]
        )
        support = 1 - (1 - q) * (1 - shared)
        output = np.concatenate((boxes[keep], local[restored]))
        gain = np.exp(
            np.r_[
                2 * support[keep] + 0.5 * blind[keep] * q[keep] ** 2,
                2 * local_q[restored],
            ]
        )
        score = output[:, 7]
        output[:, 7] = score * gain / (1 + score * (gain - 1))
        return output[np.argsort(-output[:, 7], kind="stable")], ctx.audit

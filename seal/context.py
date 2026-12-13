from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class OnlineFrame:
    tick: int
    pose: np.ndarray
    ego: np.ndarray
    own: dict
    views: tuple
    accepted: tuple
    audit: dict
    frozen_boxes: np.ndarray
    nms: float
    cache: dict


def source_audit(audit):
    """Copy the decision rows when a candidate changes source state or correction."""
    return {source: row.copy() for source, row in audit.items()}


def with_decisions(ctx, audit, accepted):
    return replace(
        ctx, audit=audit, accepted=tuple(accepted), frozen_boxes=None, cache={}
    )


def observation(receiver, tick, pose, ego, own, views):
    accepted, audit = receiver(tick, ego, own, views)
    return OnlineFrame(
        tick, pose, ego, own, tuple(views), tuple(accepted), audit, None, 0.15, {}
    )

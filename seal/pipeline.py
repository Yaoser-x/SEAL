__all__ = [
    "Pipeline",
    "observation",
    "with_decisions",
    "protect_raw",
    "fuse",
    "clusters",
    "Evidence",
    "Confirmed",
]
import numpy as np

from .context import observation, with_decisions
from .m1 import clusters, fuse
from .m2 import proposals
from .m2_recovery import RecoveryDecision, _assessment, _rewrite
from .m3 import BiasEstimator
from .online import pair, project
from .protocol import TUNABLE
from .seal_v5 import (
    EVAL_IOU_MARGIN,
    MAX_AGE_TICKS,
    SAFE_POS_M,
    SAFE_YAW_RAD,
    association,
    difference,
)
from .seal_v6_1 import SEALv6_1


class Release(SEALv6_1):
    def decide(self, view, history, state):
        super().decide(view, history, state)
        if state.reference is not None:
            return
        d = state.audit
        if (
            state.decision != "isolate"
            or not state.suspicious
            or state.contradicted
            or state.probation
            or d["jumped"]
            or d["spatial_alarm"]
            or d["ambiguous_repair"]
            or state.transition is not None
            or state.excursion is not None
            or state.motion_confidence < 0.95
            or state.sample <= state.segment
        ):
            return
        # Charge dispersion and current integrated correction to one common physical margin.
        xy = np.linalg.norm(state.prior[:2]) + 2 * d["pose_sigma_m"]
        yaw = abs(state.prior[2]) + 2 * np.deg2rad(d["pose_sigma_yaw_deg"])
        if (xy / SAFE_POS_M) ** 2 + (yaw / SAFE_YAW_RAD) ** 2 > 0.25:
            return
        if d["anchors"]:
            ego = history[state.sample][0]
            i, j = association(ego, view.boxes, self.sigma, self.z_reject)
            residual = np.linalg.norm(ego[i, :2] - view.boxes[j, :2], axis=1)
            if np.median(residual) > SAFE_POS_M:
                return
        # One packet only. Preserve the suspicious flag for fresh tests on the next packet.
        state.decision = "retain"
        d["innovation_release"] = True


class Confirmed(Release):
    def register_plateau(self, state, sample):
        if not self.modes or state.reference is not None:
            return
        for center, first in state.modes:
            delta = difference(state.prior, center)
            # Joint discrepancy in units of the physical tolerance. The midpoint
            # consumes at most one eighth of the tolerance from disagreement.
            if np.linalg.norm(delta / [SAFE_POS_M, SAFE_POS_M, SAFE_YAW_RAD]) <= 0.25:
                if sample - first > MAX_AGE_TICKS:
                    state.reference = difference(center, -0.5 * delta)
                return
        state.modes.append((state.prior.copy(), sample))


def protect_raw(raw, corrected):
    """Prefer a vetted nominal decision until an independent source alarm."""
    observed = (k for k, row in raw.audit.items() if row["state"] != "isolate")
    accepted = dict(zip(observed, raw.accepted, strict=True))
    audit = dict(corrected.audit)
    output = []
    for key, decision in corrected.audit.items():
        if decision["state"] == "isolate":
            continue
        before = raw.audit[key]
        alarm = (
            before["spatial_alarm"] or before["startup_conflict"] or before["jumped"]
        )
        if (
            before["state"] == "retain"
            and decision["repair_reason"] == "m3_bias"
            and not alarm
        ):
            audit[key] = before
            output.append(accepted[key])
        else:
            output.append(corrected.accepted[len(output)])
    return with_decisions(corrected, audit, output)


class BoundedRecovery(RecoveryDecision):
    """Discount additional raw observations by unmodeled lateral motion."""

    def __init__(self, model):
        super().__init__(model, "cooperative")

    def apply(self, ctx):
        audit, accepted = super().apply(ctx)
        active = (key for key, row in audit.items() if row["state"] != "isolate")
        boxes = dict(zip(active, accepted, strict=True))
        for row in proposals(ctx):
            key = row.source
            original = ctx.audit[key]
            if (
                original["state"] != "retain"
                or original["jumped"]
                or original["startup_conflict"]
                or original["spatial_alarm"]
                or original["ambiguous_repair"]
            ):
                continue
            # A 2 m/s unresolved cross-track velocity consumes a box's margin
            # at a rate depending on its width. Original accepted scores stay fixed.
            elapsed = 0.1 * (ctx.tick - original["sample"])
            margin = EVAL_IOU_MARGIN * row.retain[:, 4]
            uncertainty = 2.0 * elapsed + 1.5 * elapsed**2
            ratio = uncertainty / margin
            raw = _assessment(
                ctx,
                row.retain,
                self.base.probabilities(row.retain_features),
                original,
                cooperative=True,
            )
            prior = (raw.score > 0.0) | (raw.shared & ~raw.veto)
            extra = (~prior) & (ratio < 1.0)
            if not np.any(extra & ~raw.reject):
                continue
            emit = ~raw.reject & (prior | extra)
            result = _rewrite(
                audit[key], row, emit, np.zeros_like(emit), raw, raw, True
            )
            result[extra[emit], 7] *= 1.0 - ratio[emit & extra] ** 2
            boxes[key] = result
        return audit, tuple(boxes[key] for key in audit if key in boxes)


class Evidence:
    def __init__(self):
        self.prev = None

    def score(self, ctx, boxes):
        xyz = project(boxes, ctx.pose)
        velocity = np.zeros((len(xyz), 2))
        groups = clusters(ctx, use_permissions=True)
        peer = np.array([g.source[0] != 0 and len(g.boxes) == 1 for g in groups], bool)
        shared = np.array(
            [g.overlap[1:].max() if len(g.boxes) > 1 else 0.0 for g in groups]
        )
        q = np.zeros(len(boxes))
        linked = np.zeros(len(boxes), bool)
        gap = 0 if self.prev is None else 0.1 * (ctx.tick - self.prev[0])
        if 0 < gap <= 0.4:
            _, old, speed, confidence = self.prev
            pred = old.copy()
            pred[:, :2] += speed * gap
            i, j = pair(pred, xyz, gate=2.5)
            err = np.linalg.norm(pred[i, :2] - xyz[j, :2], axis=1)
            width = np.maximum(0.2, 0.25 * xyz[j, 4])
            shape = np.abs(
                np.log(np.maximum(0.01, old[i, 4:6]) / np.maximum(0.01, xyz[j, 4:6]))
            ).sum(axis=1)
            q[j] = (old[i, 7] + confidence[i]) * 0.5 / (1 + (err / width) ** 2 + shape)
            linked[j] = True
            velocity[j] = (xyz[j, :2] - old[i, :2]) / gap
        s = boxes[:, 7]
        support = 1 - (1 - q) * (1 - shared)
        self.prev = ctx.tick, xyz, velocity, s + (1 - s) * support
        # A bounded log-odds update rewards independent geometry or consistent motion.
        gain = np.exp(2 * support)
        result = boxes.copy()
        result[:, 7] = s * gain / (1 + s * (gain - 1))
        weak = peer & ~linked & (gap > 0) & (gap <= 0.4)
        screened = result.copy()
        screened[weak, 7] *= 0.5 + 0.5 * s[weak]
        screened = screened[~(weak & (s < 0.35))]
        return tuple(x[np.argsort(-x[:, 7], kind="stable")] for x in (result, screened))


class Pipeline:
    def __init__(self, enabled, models):
        self.core = Confirmed(**TUNABLE, modes=enabled)
        self.filter = BiasEstimator("q_slow")
        self.policy = BoundedRecovery(models["m2"])

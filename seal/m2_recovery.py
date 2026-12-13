"""Readout recovery probes using the already fitted M2 prediction heads.

Cooperative credits current geometrically supported shared detections.
Protected starts from the admitted v6.1/M3 target action and requests
current contradictory evidence before removing it. Both preserve physical
repair eligibility and leave packet scores attached to their geometry.
"""

from dataclasses import dataclass

import numpy as np
import shapely

from .context import source_audit
from .m2 import (
    EGO_COST,
    RANK_COST,
    REFINE_MIN_COMPATIBILITY,
    SUPPRESS_MAX_HARM,
    Decision,
    proposals,
)
from .online import corners

VARIANTS = ("cooperative", "protected")
SUPPORT_IOU = 0.50
MAX_AXIAL_YAW_SIN = 0.50
MIN_SIZE_RATIO = 2.0 / 3.0
HIGH_RANK_RISK = 0.50
MIN_MATCH = 0.50
SHARED_WEIGHT = 1.0


@dataclass(frozen=True)
class Assessment:
    prediction: np.ndarray
    shared: np.ndarray
    veto: np.ndarray
    reject: np.ndarray
    score: np.ndarray


def _ego_polygons(ctx):
    if "M2.recovery.ego" not in ctx.cache:
        polygons = shapely.polygons(corners(ctx.ego))
        ctx.cache["M2.recovery.ego"] = (
            polygons,
            shapely.STRtree(polygons),
            shapely.area(polygons),
        )
    return ctx.cache["M2.recovery.ego"]


def _evidence(ctx, boxes):
    """A directed NMS contest and same-target geometry are distinct events."""
    shared = np.zeros(len(boxes), dtype=bool)
    contested, overlaps = shared.copy(), shared.copy()
    if not len(boxes) or not len(ctx.ego):
        return shared, contested, overlaps
    ego_polygons, tree, areas = _ego_polygons(ctx)
    polygons = shapely.polygons(corners(boxes))
    i, j = tree.query(polygons, predicate="intersects")
    if not len(i):
        return shared, contested, overlaps

    inter = shapely.area(shapely.intersection(polygons[i], ego_polygons[j]))
    union = shapely.area(polygons)[i] + areas[j] - inter
    actor, rival = boxes[i], ctx.ego[j]
    size_min = np.minimum(actor[:, 4:6], rival[:, 4:6])
    size_max = np.maximum(actor[:, 4:6], rival[:, 4:6])
    consistent = (inter >= SUPPORT_IOU * union) & (
        np.abs(np.sin(actor[:, 6] - rival[:, 6])) <= MAX_AXIAL_YAW_SIN
    )
    consistent &= np.all(size_min >= MIN_SIZE_RATIO * size_max, axis=1)
    contested_pair = inter > ctx.nms * union
    shared[i[consistent]] = True
    overlaps[i[contested_pair]] = True
    contested[i[contested_pair & ~consistent & (actor[:, 7] > rival[:, 7])]] = True
    return shared, contested, overlaps


def _assessment(ctx, boxes, prediction, diag, cooperative):
    shared, contested, overlaps = _evidence(ctx, boxes)
    match, novel, rank_fp, ego_harm, compatible = prediction.T
    veto = contested & (ego_harm > SUPPRESS_MAX_HARM)
    source_warning = diag.get("startup_conflict", False) or (
        diag.get("jumped", False) and diag["alignment_m"] is not None
    )
    corroborated_rank = (~shared & (overlaps | source_warning)) & (
        rank_fp >= HIGH_RANK_RISK
    )
    reject = (match < MIN_MATCH) & (veto | corroborated_rank)
    # The learned novelty and AP70-match heads use different targets. Only
    # their nonnegative mass difference can provide extra shared-match credit.
    shared_value = shared * np.minimum(np.maximum(0.0, match - novel), compatible)
    score = (
        novel
        + cooperative * SHARED_WEIGHT * shared_value
        - RANK_COST * rank_fp
        - EGO_COST * ego_harm
    )
    return Assessment(prediction, shared, veto, reject, score)


def _rewrite(diag, row, emit, repair, retain, corrected, cooperative):
    used = repair[emit]
    predict = np.where(repair[:, None], corrected.prediction, retain.prediction)[emit]
    shared = np.where(repair, corrected.shared, retain.shared)[emit]
    veto = np.where(repair, corrected.veto, retain.veto)[emit]
    suppress = ~veto
    # In the cooperative arm direct same-target geometry also admits refinement
    # if the independent compatibility head is conservative. M1 still checks both ends.
    refine = (
        (~veto & (shared | (predict[:, 4] >= REFINE_MIN_COMPATIBILITY)))
        if cooperative
        else ~veto
    )
    boxes = np.where(repair[:, None], row.repair, row.retain)[emit]
    diag.update(
        state="repair" if used.any() else "retain" if len(boxes) else "isolate",
        repaired_targets=int(used.sum()),
        retained_targets=int((~used).sum()),
        repair_eligible=int(row.legal.sum()),
        retained=len(boxes),
        packet_indices=row.indices[emit],
        repair_mask=used,
        suppress_mask=suppress,
        refine_mask=refine,
        observation_allowed=bool(len(boxes)),
        repair_allowed=bool(used.any()),
        suppression_allowed=bool(suppress.any()),
        refinement_allowed=bool(refine.any()),
        m2_predictions=predict,
        m2_shared_targets=int(shared.sum()),
        m2_suppression_veto=int(veto.sum()),
        m2_rejected_targets=int((~emit).sum()),
    )
    if diag.get("m3_target_covariance") is not None:
        covariance = np.asarray(diag["m3_target_covariance"], dtype=float)[emit]
        covariance[~used] = np.nan
        diag["m3_target_covariance"] = covariance
    if not used.any():
        diag.update(
            shift=[0.0, 0.0, 0.0],
            repair_quality=None,
            repair_reason=None,
            pose_covariance=None,
        )
    return boxes


class RecoveryDecision:
    def __init__(self, model, variant, coverage=1.0):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown M2 recovery variant {variant}")
        self.variant = variant
        self.base = Decision(model, coverage=coverage)
        self.fitted = self.base.fitted

    def apply(self, ctx):
        cooperative = self.variant == "cooperative"
        rows = proposals(ctx)
        audit = source_audit(ctx.audit)
        assessments, preferences = [], []
        for row in rows:
            diag = audit[row.source]
            retain = _assessment(
                ctx,
                row.retain,
                self.base.probabilities(row.retain_features),
                diag,
                cooperative,
            )
            corrected = (
                _assessment(
                    ctx,
                    row.repair,
                    self.base.probabilities(row.repair_features),
                    diag,
                    cooperative,
                )
                if row.legal.any()
                else retain
            )
            raw_gain = corrected.score - np.maximum(retain.score, self.base.min_value)
            if cooperative:
                accept_raw = (~retain.reject) & (
                    (retain.score > self.base.min_value)
                    | (retain.shared & ~retain.veto)
                )
                keep_repair = corrected.shared & ~corrected.veto & ~corrected.reject
                repair_value = np.where(keep_repair, 3.0 + raw_gain, raw_gain)
            else:
                baseline_raw = ~row.legal
                accept_raw = (~retain.reject) & (
                    baseline_raw | ~retain.veto | (retain.score > self.base.min_value)
                )
                # If the frame cap is below 1, preserve strongest shared repairs first.
                repair_value = 3.0 + corrected.shared + corrected.score
            repair_value = np.where(
                row.legal & ~corrected.reject, repair_value, -np.inf
            )
            assessments.append((retain, corrected, accept_raw))
            preferences.append(repair_value)

        repair = np.zeros(sum(len(row.legal) for row in rows), dtype=bool)
        cap = int(
            self.base.repair_fraction * sum(np.count_nonzero(row.legal) for row in rows)
        )
        if cap:
            priority = np.concatenate(preferences)
            best = np.argsort(-priority, kind="stable")[:cap]
            repair[best[priority[best] > 0]] = True

        accepted, cursor = [], 0
        for row, (retain, corrected, accept_raw) in zip(rows, assessments, strict=True):
            chosen = repair[cursor : cursor + len(row.legal)]
            cursor += len(row.legal)
            emit = chosen | accept_raw
            boxes = _rewrite(
                audit[row.source], row, emit, chosen, retain, corrected, cooperative
            )
            if len(boxes):
                accepted.append(boxes)

        for diag in audit.values():
            if "m2_predictions" not in diag:
                diag.update(
                    repair_eligible=0,
                    repaired_targets=0,
                    retained_targets=0,
                    m2_shared_targets=0,
                    m2_suppression_veto=0,
                    m2_rejected_targets=0,
                )
        return audit, tuple(accepted)

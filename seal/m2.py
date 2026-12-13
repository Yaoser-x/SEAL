"""Causal choice of retain, repair or isolate with target-level permissions."""

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np

from .context import source_audit
from .online import Tracker, apply_pose, rotation
from .protocol import DT
from .seal_v5 import MAX_AGE

FEATURES = (
    "age_s",
    "transport_delay_s",
    "raw_score",
    "action_score",
    "peer_range_m",
    "width_m",
    "length_m",
    "speed_mps",
    "extrapolated_travel_m",
    "ego_observed",
    "ego_count",
    "ego_distance_m",
    "ego_distance_at_capture_geometry_m",
    "ego_distance_lengths",
    "ego_yaw_disagreement",
    "ego_fraction_above_action_score",
    "anchors",
    "anchored",
    "pose_innovation",
    "motion_confidence",
    "timing_sigma_ms",
    "pose_sigma_m",
    "pose_sigma_yaw_deg",
    "alignment_available",
    "alignment_m",
    "repair_diagnostics_available",
    "repair_current_residual",
    "repair_agreement",
    "proposed_repair",
    "target_uncertainty_m",
    "target_covariance_available",
)
HEADS = ("match", "novel", "rank_fp", "ego_harm", "refine_compatible")
MODEL_VERSION = 1
VARIANTS = ("value", "risk_only", "no_authority", "passthrough")
RANK_COST = 0.5
EGO_COST = 1.0
SUPPRESS_MAX_HARM = 0.10
REFINE_MIN_COMPATIBILITY = 0.50


@dataclass(frozen=True)
class Proposals:
    source: str
    indices: np.ndarray
    retain: np.ndarray
    repair: np.ndarray
    legal: np.ndarray
    retain_features: np.ndarray
    repair_features: np.ndarray


def _project(view, tick, segment, shift):
    world = apply_pose(view.boxes, view.packet.pose[:2], shift)
    if tick == view.packet.sample:
        return world
    velocity = view.speed @ rotation(shift[2]).T
    if view.prior[0][0].sample < segment:
        tracker = Tracker()
        for past, projected, _ in view.prior:
            if past.sample >= segment:
                _, velocity = tracker.update(
                    past.sample, apply_pose(projected, past.pose[:2], shift)
                )
    return view.extrapolate(tick, boxes=world, speed=velocity)


def _packet_indices(ctx, view, diag, boxes):
    if "packet_indices" in diag:
        return np.asarray(diag["packet_indices"], dtype=int)
    if len(boxes) == len(view.boxes) or not len(boxes):
        return np.arange(len(boxes))
    # Frozen unanchored repairs remove already-covered rows. Geometry survives unchanged.
    full = _project(view, ctx.tick, diag["segment"], diag["shift"])
    candidates = defaultdict(deque)
    for index, row in enumerate(full):
        candidates[tuple(row[:7])].append(index)
    return np.asarray(
        [candidates[tuple(row[:7])].popleft() for row in boxes], dtype=int
    )


def _target_uncertainty(view, diag, boxes, ranges, repaired):
    fallback = np.hypot(
        diag["pose_sigma_m"], ranges * np.deg2rad(diag["pose_sigma_yaw_deg"])
    )
    cov = diag.get("m3_target_covariance") if repaired else None
    covariance = diag.get("pose_covariance") if repaired else None
    if cov is None and covariance is not None:
        # World translation plus yaw in rad, about the source sensor pivot.
        delta = boxes[:, :2] - view.packet.pose[:2] - np.asarray(diag["shift"][:2])
        jacobian = np.tile(np.eye(2, 3), (len(boxes), 1, 1))
        jacobian[:, 0, 2], jacobian[:, 1, 2] = -delta[:, 1], delta[:, 0]
        cov = jacobian @ covariance @ jacobian.transpose(0, 2, 1)
    if cov is None:
        return fallback, np.zeros(len(boxes), dtype=bool)
    cov = np.asarray(cov)
    valid = np.isfinite(cov).all(axis=(1, 2))
    fallback[valid] = np.sqrt(
        np.maximum(0.0, np.linalg.eigvalsh(cov[valid, :2, :2])[:, -1])
    )
    return fallback, valid


def _features(ctx, view, diag, ids, boxes, *, repaired):
    packet, ego = view.packet, ctx.ego
    local = packet.local[ids]
    count = len(boxes)
    age = DT * (ctx.tick - packet.sample)
    ranges, speed = (
        np.linalg.norm(local[:, :2], axis=1),
        np.linalg.norm(view.speed[ids], axis=1),
    )
    quality, alignment = diag["repair_quality"], diag["alignment_m"]
    observed = len(ego) > 0
    ego_distance = before_distance = distance_lengths = yaw = above = np.zeros(count)
    if observed and count:
        distances = np.linalg.norm(boxes[:, None, :2] - ego[None, :, :2], axis=2)
        near_id = np.argmin(distances, axis=1)
        near = ego[near_id]
        ego_distance = distances[np.arange(count), near_id]
        before_distance = np.linalg.norm(
            view.boxes[ids, None, :2] - ego[None, :, :2], axis=2
        ).min(axis=1)
        distance_lengths = ego_distance / np.maximum(
            0.5 * (boxes[:, 5] + near[:, 5]), 0.01
        )
        yaw = np.abs(np.sin(boxes[:, 6] - near[:, 6]))
        above = np.mean(ego[None, :, 7] > boxes[:, 7, None], axis=1)
    uncertainty, covariance_available = _target_uncertainty(
        view, diag, boxes, ranges, repaired
    )
    columns = (
        age,
        (packet.arrival_ms - 100 * packet.sample) / 1000,
        local[:, 7],
        boxes[:, 7],
        ranges,
        local[:, 4],
        local[:, 5],
        speed,
        age * speed,
        observed,
        len(ego),
        ego_distance,
        before_distance,
        distance_lengths,
        yaw,
        above,
        diag["anchors"],
        diag["anchored"],
        diag["pose_innovation"],
        diag["motion_confidence"],
        diag["timing_sigma_ms"],
        diag["pose_sigma_m"],
        diag["pose_sigma_yaw_deg"],
        alignment is not None,
        alignment or 0.0,
        quality is not None,
        quality["current_residual"] if quality else 0.0,
        quality["agreement"] if quality else 0.0,
        repaired,
        uncertainty,
        covariance_available,
    )
    return np.column_stack([np.broadcast_to(values, (count,)) for values in columns])


def proposals(ctx):
    """Return retain shadows and corresponding vetted repair proposals in source order."""
    cached = ctx.cache.get("M2.proposals")
    if cached is not None:
        return cached
    views = {view.packet.source: view for view in ctx.views}
    active = (
        (source, diag)
        for source, diag in ctx.audit.items()
        if diag["state"] != "isolate"
    )
    result = []
    for (source, diag), boxes in zip(active, ctx.accepted, strict=True):
        view = views[source]
        ids = _packet_indices(ctx, view, diag, boxes)
        if ids.shape != (len(boxes),) or np.any((ids < 0) | (ids >= len(view.boxes))):
            raise ValueError(
                "packet_indices must refer to each admitted proposal's original packet row"
            )
        legal = np.asarray(
            diag.get("repair_mask", np.full(len(boxes), diag["state"] == "repair")),
            dtype=bool,
        )
        if legal.shape != (len(boxes),):
            raise ValueError("repair_mask must align with the admitted source boxes")
        retain = boxes
        if legal.any():
            age = DT * (ctx.tick - view.packet.sample)
            retain = boxes.copy()
            shadow = _project(view, ctx.tick, diag["segment"], (0.0, 0.0, 0.0))[
                ids[legal]
            ]
            shadow[:, 7] *= diag["motion_confidence"] / (1 + (age / MAX_AGE) ** 2 / 2)
            retain[legal] = shadow
        r_features = _features(ctx, view, diag, ids, retain, repaired=False)
        p_features = (
            _features(ctx, view, diag, ids, boxes, repaired=True)
            if legal.any()
            else r_features
        )
        result.append(
            Proposals(source, ids, retain, boxes, legal, r_features, p_features)
        )
    ctx.cache["M2.proposals"] = tuple(result)
    return ctx.cache["M2.proposals"]


def _heuristic(features):
    age, _, raw, action = features[:, :4].T
    observed, distance = features[:, [9, 13]].T
    trust, repaired, target_sigma = features[:, [19, 28, 29]].T
    support = observed * np.exp(-3 * distance**2)
    reliability = np.where(repaired > 0, 1 / (1 + target_sigma), trust)
    match = np.clip(
        (0.60 * action + 0.25 * raw + 0.15 * support) * reliability * np.exp(-age), 0, 1
    )
    return np.column_stack(
        (
            match,
            match * (1 - support),
            (1 - match) * action**2,
            (1 - support) * observed * action**2 * np.exp(-distance),
            match * support,
        )
    )


class Decision:
    def __init__(self, model, variant="value", coverage=1.0):
        self.variant = "risk_only" if variant == "risk" else variant
        if self.variant not in VARIANTS:
            raise ValueError(f"Unknown M2 variant {variant}")
        point = (
            coverage if isinstance(coverage, dict) else {"repair_fraction": coverage}
        )
        self.repair_fraction = float(point.get("repair_fraction", 1.0))
        self.min_value = float(point.get("min_value", 0.0))
        if not 0 <= self.repair_fraction <= 1 or not np.isfinite(self.min_value):
            raise ValueError(
                "Expected a repair fraction in [0, 1] and finite minimum value"
            )
        self.fitted = model is not None
        if self.fitted:
            if (
                model["schema"] != MODEL_VERSION
                or tuple(model["features"]) != FEATURES
                or tuple(model["heads"]) != HEADS
            ):
                raise ValueError("M2 model schema mismatch")
            self.beta = np.asarray(model["coefficients"], dtype=float)
            self.offset = np.asarray(model["intercepts"], dtype=float)

    def probabilities(self, features):
        if not self.fitted:
            return _heuristic(features)
        logits = features @ self.beta + self.offset
        return 1 / (1 + np.exp(-np.clip(logits, -50, 50)))

    def _value(self, predictions):
        benefit = predictions[:, 0 if self.variant == "risk_only" else 1]
        return benefit - RANK_COST * predictions[:, 2] - EGO_COST * predictions[:, 3]

    def apply(self, ctx):
        if self.variant == "passthrough":
            return ctx.audit, ctx.accepted
        rows = proposals(ctx)
        audit = source_audit(ctx.audit)
        choices, gains = [], []
        for row in rows:
            retain = self.probabilities(row.retain_features)
            repaired = (
                self.probabilities(row.repair_features) if row.legal.any() else retain
            )
            retain_value = self._value(retain)
            repair_gain = self._value(repaired) - np.maximum(
                self.min_value, retain_value
            )
            gain = np.where(row.legal, repair_gain, -np.inf)
            gains.append(gain)
            choices.append((retain, repaired, retain_value > self.min_value))

        selected = np.zeros(sum(len(row.legal) for row in rows), dtype=bool)
        cap = int(
            self.repair_fraction * sum(np.count_nonzero(row.legal) for row in rows)
        )
        if cap:
            improvements = np.concatenate(gains)
            order = np.argsort(-improvements, kind="stable")[:cap]
            selected[order[improvements[order] > 0]] = True

        accepted, cursor = [], 0
        for row, (retain, repaired, keep_retain) in zip(rows, choices, strict=True):
            count = len(row.legal)
            repair = selected[cursor : cursor + count]
            cursor += count
            emit = repair | keep_retain
            predictions = np.where(repair[:, None], repaired, retain)[emit]
            boxes = np.where(repair[:, None], row.repair, row.retain)[emit]
            suppress = predictions[:, 3] <= SUPPRESS_MAX_HARM
            refine = predictions[:, 4] >= REFINE_MIN_COMPATIBILITY
            if self.variant == "no_authority":
                suppress[:], refine[:] = True, True

            emitted_repair = repair[emit]
            diag = audit[row.source]
            diag.update(
                state="repair"
                if emitted_repair.any()
                else "retain"
                if len(boxes)
                else "isolate",
                repaired_targets=int(emitted_repair.sum()),
                retained_targets=int((~emitted_repair).sum()),
                repair_eligible=int(row.legal.sum()),
                retained=len(boxes),
                packet_indices=row.indices[emit],
                repair_mask=emitted_repair,
                suppress_mask=suppress,
                refine_mask=refine,
                observation_allowed=bool(len(boxes)),
                repair_allowed=bool(emitted_repair.any()),
                suppression_allowed=bool(suppress.any()),
                refinement_allowed=bool(refine.any()),
                m2_predictions=predictions,
            )
            if diag.get("m3_target_covariance") is not None:
                covariance = np.asarray(diag["m3_target_covariance"], dtype=float)[emit]
                covariance[~emitted_repair] = np.nan
                diag["m3_target_covariance"] = covariance
            if not emitted_repair.any():
                diag.update(
                    shift=[0.0, 0.0, 0.0],
                    repair_quality=None,
                    repair_reason=None,
                    pose_covariance=None,
                )
            if len(boxes):
                accepted.append(boxes)

        for diag in audit.values():
            if "m2_predictions" not in diag:
                diag.update(repair_eligible=0, repaired_targets=0, retained_targets=0)
        return audit, tuple(accepted)

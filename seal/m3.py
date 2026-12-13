"""Causal planar pose-bias correction from independent common-view directions."""

from dataclasses import dataclass, field
from functools import cache

import numpy as np
from scipy.special import erf

from .context import source_audit
from .online import Tracker, apply_pose, rotation
from .protocol import DT, MAX_AGE_TICKS
from .seal_v5 import CHI2_95_2D, EVAL_IOU_MARGIN, MAX_AGE, RAYLEIGH_MEDIAN, association
from .seal_v6 import spatial_evidence

VARIANTS = ("frozen", "q_slow", "q_base", "q_fast", "dual", "adaptive")
# Standard deviations per square-root second, in metres, metres, radians.
PROCESS = {
    "q_slow": (0.10, 0.10, np.deg2rad(0.55)),
    "q_base": (0.24, 0.24, np.deg2rad(1.20)),
    "q_fast": (0.70, 0.70, np.deg2rad(3.50)),
}
STATE_SCALE = np.array([0.50, 0.50, np.deg2rad(2.0)])
INITIAL_SD = np.array([0.70, 0.70, np.deg2rad(4.0)])
POSTERIOR_FLOOR = np.array([0.12, 0.12, np.deg2rad(0.50)])
MEASUREMENT_FLOOR_M = 0.16
MIN_INFORMATION = 1.0
TRACK_REUSE_TICKS = 4
PACKET_INFORMATION_CAP = 4.0
RESET_TICKS = 12
HOLDOUT_MODULUS = 3
MIN_SUPPORT_PACKETS = 2
MIN_SHIFT_M = 0.35
MIN_YAW_RAD = np.deg2rad(1.50)
MAX_SHIFT_M = 2.0
MAX_YAW_RAD = np.deg2rad(8.0)
MAX_VALIDATION_RESIDUAL = 1.50
MIN_VALIDATION_GAIN = 0.35
MIN_VALIDATION_AGREEMENT = 2 / 3
MIN_AXIS_GAIN = 0.08
MIN_REPLACEMENT_GAIN = 0.15
INNOVATION_TIMESCALE_S = 0.35
INNOVATION_LIMIT = 8.0
SE2_TANGENT = np.array([[0.0, -1.0], [1.0, 0.0]])


@cache
def frozen_gates():
    from .protocol import TUNABLE as tunable

    return tunable["z_admit"], tunable["z_reject"]


@dataclass(frozen=True)
class Pairs:
    ego: np.ndarray
    peer: np.ndarray
    ids: np.ndarray
    sigma: np.ndarray


@dataclass(frozen=True)
class Measurement:
    operator: np.ndarray
    value: np.ndarray
    covariance: np.ndarray
    rank: int
    independent_yaw: bool
    condition: float
    effective_tracks: float


@dataclass(frozen=True)
class Proposal:
    shift: np.ndarray
    covariance: np.ndarray
    validation: dict


@dataclass
class SourceState:
    sample: int
    origin: np.ndarray
    mean: np.ndarray
    covariance: np.ndarray
    used_tracks: dict = field(default_factory=dict)
    adaptive_scale: float = 1.0
    fast_weight: float = 0.0
    support_packets: int = 0
    proposal: Proposal | None = None
    evidence: dict = field(default_factory=dict)


def folded_pairs(ctx, view):
    """Fit never sees held-out ego tracks, even through shared matching."""
    cached = ctx.cache.setdefault("m3.pairs", {})
    packet = view.packet
    source = packet.source
    if source in cached:
        return cached[source]
    ego, ids = ctx.own[packet.sample]
    diag = ctx.audit[source]
    scale = diag["sigma"]
    _, reject = frozen_gates()
    fit_rows = np.flatnonzero(ids % HOLDOUT_MODULUS != 0)
    validation_rows = np.flatnonzero(ids % HOLDOUT_MODULUS == 0)
    a, fitted_peer = association(ego[fit_rows], view.boxes, scale, reject)
    peer_free = np.ones(len(view.boxes), dtype=bool)
    peer_free[fitted_peer] = False
    peer_rows = np.flatnonzero(peer_free)
    c, d = association(ego[validation_rows], view.boxes[peer_rows], scale, reject)

    def selected(left, right):
        own, remote = ego[left], view.boxes[right]
        sigma = np.maximum(
            MEASUREMENT_FLOOR_M, scale * np.sqrt(own[:, 5] * remote[:, 5])
        )
        return Pairs(own, remote, ids[left], sigma)

    cached[source] = (
        selected(fit_rows[a], fitted_peer),
        selected(validation_rows[c], peer_rows[d]),
    )
    return cached[source]


def pose_jacobian(offsets):
    design = np.zeros((len(offsets), 2, 3))
    design[:, 0, 0] = design[:, 1, 1] = 1.0
    design[:, :, 2] = offsets @ SE2_TANGENT.T
    return design


def fit_measurement(pairs, origin, reuse):
    if len(pairs.ids) < 2:
        return None
    admit, reject = frozen_gates()
    difference = pairs.ego[:, :2] - pairs.peer[:, :2]
    inflated = pairs.sigma / np.sqrt(reuse)
    geometry = spatial_evidence(
        pairs.ego, pairs.peer, difference, inflated, origin, admit, reject
    )
    if geometry is None or abs(geometry["shift"][2]) > MAX_YAW_RAD:
        shift = np.r_[np.average(difference, axis=0, weights=1 / inflated**2), 0.0]
        yaw_fit = False
    else:
        shift = geometry["shift"]
        yaw_fit = True

    rotated = (pairs.peer[:, :2] - origin) @ rotation(shift[2]).T
    residual = difference - (rotated - (pairs.peer[:, :2] - origin)) - shift[:2]
    normalized = np.linalg.norm(residual, axis=1) / pairs.sigma
    scatter = float(np.median(normalized))
    if scatter > admit:
        return None
    robust = np.minimum(1.0, CHI2_95_2D / np.maximum(normalized, 1e-12))
    precisions = robust / inflated**2
    design = pose_jacobian(rotated) * STATE_SCALE
    information = np.einsum("nki,nkj,n->ij", design, design, precisions)
    eigenvalues, directions = np.linalg.eigh(information)
    keep = eigenvalues >= MIN_INFORMATION
    if not yaw_fit:
        keep[0] = False
    if not np.any(keep):
        return None
    kept = eigenvalues[keep]
    basis = directions[:, keep].T
    operator = basis / STATE_SCALE
    score = np.einsum("nki,nk,n->i", design, residual, precisions)
    value = operator @ shift + (basis @ score) / kept
    inflation = max(1.0, scatter / RAYLEIGH_MEDIAN)
    covariance = np.diag(inflation**2 / kept)
    rank = int(np.count_nonzero(keep))
    return Measurement(
        operator,
        value,
        covariance,
        rank,
        yaw_fit and rank == 3,
        float(kept[-1] / kept[0]),
        float(reuse.sum()),
    )


def covariance_floor(matrix):
    normalized = (matrix + matrix.T) / (2 * np.outer(POSTERIOR_FLOOR, POSTERIOR_FLOOR))
    values, vectors = np.linalg.eigh(normalized)
    floor = (vectors * np.maximum(values, 1.0)) @ vectors.T
    return floor * np.outer(POSTERIOR_FLOOR, POSTERIOR_FLOOR)


def move_chart(mean, covariance, relative_origin):
    """Represent the same world-rigid correction about the next reported origin."""
    yaw_rotation = rotation(mean[2])
    transported = mean.copy()
    transported[:2] += (yaw_rotation - np.eye(2)) @ relative_origin
    chart = np.eye(3)
    chart[:2, 2] = yaw_rotation @ SE2_TANGENT @ relative_origin
    return transported, chart @ covariance @ chart.T


def pair_errors(pairs, origin, shift):
    moved = apply_pose(pairs.peer, origin, shift)
    return np.linalg.norm(pairs.ego[:, :2] - moved[:, :2], axis=1) / pairs.sigma


def validated_proposal(mean, covariance, heldout, origin, measurement):
    if not len(heldout.ids):
        return None
    translation_sd = float(np.sqrt(np.linalg.eigvalsh(covariance[:2, :2])[-1]))
    yaw_sd = float(np.sqrt(covariance[2, 2]))
    translation = (
        translation_sd <= STATE_SCALE[0]
        and MIN_SHIFT_M <= np.linalg.norm(mean[:2]) <= MAX_SHIFT_M
    )
    yaw = (
        measurement.independent_yaw
        and len(heldout.ids) >= 2
        and yaw_sd <= STATE_SCALE[2]
        and MIN_YAW_RAD <= abs(mean[2]) <= MAX_YAW_RAD
    )
    if not (translation or yaw):
        return None

    def error(shift):
        return pair_errors(heldout, origin, shift)

    zeros = np.zeros(3)
    shift = np.r_[mean[:2] if translation else zeros[:2], mean[2] if yaw else 0.0]
    if translation and yaw:
        both = error(shift)
        translation = (
            float(np.median(error(np.r_[0.0, 0.0, shift[2]]) - both)) >= MIN_AXIS_GAIN
        )
        yaw = float(np.median(error(np.r_[shift[:2], 0.0]) - both)) >= MIN_AXIS_GAIN
        if not (translation or yaw):
            return None
        if not translation:
            shift[:2] = 0.0
        if not yaw:
            shift[2] = 0.0

    before, after = error(zeros), error(shift)
    residual = float(np.median(after))
    gain = float(np.median(before - after))
    agreement = float(np.mean(before > after))
    if (
        residual > MAX_VALIDATION_RESIDUAL
        or gain < MIN_VALIDATION_GAIN
        or agreement < MIN_VALIDATION_AGREEMENT
    ):
        return None
    validation = dict(
        holdout_tracks=heldout.ids.tolist(),
        residual=residual,
        current_residual=residual,
        current_gain=gain,
        agreement=agreement,
        translation=bool(translation),
        yaw=bool(yaw),
        translation_sd_m=translation_sd,
        yaw_sd_rad=yaw_sd,
    )
    return Proposal(shift, covariance.copy(), validation)


def repair_output(ctx, view, row, proposal):
    packet, shift, validation = view.packet, proposal.shift, proposal.validation
    origin = packet.pose[:2]
    boxes = apply_pose(view.boxes, origin, shift)
    indices = np.arange(len(boxes))
    age = DT * (ctx.tick - packet.sample)
    if age:
        velocity = view.speed @ rotation(shift[2]).T
        if view.prior[0][0].sample < row["segment"]:
            tracker = Tracker()
            for prior, projected, _ in view.prior:
                if prior.sample >= row["segment"]:
                    previous_shift, _ = move_chart(
                        shift, proposal.covariance, prior.pose[:2] - origin
                    )
                    _, velocity = tracker.update(
                        prior.sample,
                        apply_pose(projected, prior.pose[:2], previous_shift),
                    )
        boxes = view.extrapolate(ctx.tick, boxes=boxes, speed=velocity)
        boxes[:, 7] /= 1 + (age / MAX_AGE) ** 2 / 2
    spread = np.maximum(
        validation["residual"] * row["sigma"] * boxes[:, 5] / np.sqrt(np.log(2.0)),
        1e-12,
    )
    boxes[:, 7] *= np.maximum(
        0.1, np.prod(erf(EVAL_IOU_MARGIN * boxes[:, 4:6] / spread[:, None]), axis=1)
    )
    if not row["anchored"]:
        _, known = association(ctx.ego, boxes, row["sigma"], frozen_gates()[1])
        keep = np.ones(len(boxes), dtype=bool)
        keep[known] = False
        boxes, indices = boxes[keep], indices[keep]
    jacobian = pose_jacobian(boxes[:, :2] - origin - shift[:2])
    return (
        boxes,
        indices,
        jacobian @ proposal.covariance @ np.swapaxes(jacobian, -1, -2),
    )


class BiasEstimator:
    """Drop-in causal pose repair, keeping frozen source admission as the fallback."""

    def __init__(self, variant="adaptive", *, replace=False):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown M3 variant {variant!r}")
        self.variant = variant
        self.replace = replace
        self.states = {}
        models = (
            ("q_slow", "q_fast")
            if variant == "dual"
            else (variant if variant in PROCESS else "q_base",)
        )
        self.process = np.square(np.array([PROCESS[model] for model in models]))

    def _initial_state(self, packet):
        return SourceState(
            packet.sample - 1,
            packet.pose[:2].copy(),
            np.zeros_like(self.process),
            np.repeat(np.diag(INITIAL_SD**2)[None], len(self.process), axis=0),
        )

    def _update_filters(self, state, origin, elapsed, measurement):
        relative = origin - state.origin
        innovations = []
        for i, noise in enumerate(self.process):
            mean, covariance = move_chart(state.mean[i], state.covariance[i], relative)
            covariance += np.diag(noise * elapsed * state.adaptive_scale)
            if measurement is not None:
                operator = measurement.operator
                projected = operator @ covariance
                innovation_cov = projected @ operator.T + measurement.covariance
                residual = measurement.value - operator @ mean
                solved = np.linalg.solve(
                    innovation_cov, np.column_stack((projected, residual))
                )
                gain = solved[:, :3].T
                innovations.append(float(residual @ solved[:, 3] / measurement.rank))
                mean += gain @ residual
                update = np.eye(3) - gain @ operator
                covariance = (
                    update @ covariance @ update.T
                    + gain @ measurement.covariance @ gain.T
                )
            state.mean[i], state.covariance[i] = mean, covariance_floor(covariance)

        coefficient = -np.expm1(-elapsed / INNOVATION_TIMESCALE_S)
        normalized = 1.0 if measurement is None else innovations[0]
        if self.variant == "adaptive":
            target = np.clip(normalized, 1.0, INNOVATION_LIMIT)
            state.adaptive_scale += coefficient * (target - state.adaptive_scale)
        if self.variant == "dual":
            target = np.clip((normalized - 1.0) / (INNOVATION_LIMIT - 1.0), 0.0, 1.0)
            state.fast_weight += coefficient * (target - state.fast_weight)
            weights = np.array((1.0 - state.fast_weight, state.fast_weight))
            mean = weights @ state.mean
            delta = state.mean - mean
            covariance = np.sum(
                weights[:, None, None]
                * (state.covariance + delta[:, :, None] * delta[:, None, :]),
                axis=0,
            )
        else:
            mean, covariance = state.mean[0], state.covariance[0]
        state.origin = origin.copy()
        return mean, covariance, None if measurement is None else normalized

    def _new_packet(self, ctx, view, state):
        packet = view.packet
        sample = packet.sample
        fitted, heldout = folded_pairs(ctx, view)
        state.used_tracks = {
            identity: seen
            for identity, seen in state.used_tracks.items()
            if sample - seen < TRACK_REUSE_TICKS
        }
        reuse = np.asarray(
            [
                min(
                    1.0,
                    (
                        sample
                        - state.used_tracks.get(identity, sample - TRACK_REUSE_TICKS)
                    )
                    / TRACK_REUSE_TICKS,
                )
                for identity in fitted.ids
            ]
        )
        reuse *= PACKET_INFORMATION_CAP / max(
            PACKET_INFORMATION_CAP, float(reuse.sum())
        )
        measurement = fit_measurement(fitted, packet.pose[:2], reuse)
        gap = sample - state.sample
        mean, covariance, innovation = self._update_filters(
            state, packet.pose[:2], gap * DT, measurement
        )
        proposal = None
        if measurement is not None:
            state.used_tracks.update(dict.fromkeys(fitted.ids, sample))
            proposal = validated_proposal(
                mean, covariance, heldout, packet.pose[:2], measurement
            )
        if gap > MAX_AGE_TICKS:
            state.support_packets = 0
        state.proposal, state.sample = proposal, sample
        state.support_packets = state.support_packets + 1 if proposal is not None else 0
        state.evidence = dict(
            fit_tracks=fitted.ids.tolist(),
            holdout_tracks=heldout.ids.tolist(),
            rank=0 if measurement is None else measurement.rank,
            condition=None if measurement is None else measurement.condition,
            effective_tracks=0.0
            if measurement is None
            else measurement.effective_tracks,
            innovation=innovation,
            process_scale=float(state.adaptive_scale),
            fast_weight=float(state.fast_weight),
            support_packets=state.support_packets,
        )

    def apply(self, ctx):
        if self.variant == "frozen" or not ctx.audit:
            return ctx.audit, ctx.accepted
        active = [
            source for source, row in ctx.audit.items() if row["state"] != "isolate"
        ]
        outputs = dict(zip(active, ctx.accepted, strict=True))
        audit = source_audit(ctx.audit)
        self.states = {
            source: state
            for source, state in self.states.items()
            if ctx.tick - state.sample <= RESET_TICKS
        }
        for view in ctx.views:
            packet = view.packet
            source = packet.source
            row = audit[source]
            state = self.states.get(source)
            if state is None or packet.sample - state.sample > RESET_TICKS:
                state = self.states[source] = self._initial_state(packet)
            if packet.sample > state.sample:
                self._new_packet(ctx, view, state)
            if packet.sample != state.sample:
                continue
            row["m3_observation"] = state.evidence.copy()
            proposal = state.proposal
            if proposal is None:
                continue
            validation = row["m3_validation"] = proposal.validation.copy()
            if state.support_packets < MIN_SUPPORT_PACKETS:
                continue
            if row["state"] == "repair":
                if not self.replace or row["repair_reason"] != "temporal":
                    continue
                _, heldout = folded_pairs(ctx, view)
                old = pair_errors(heldout, packet.pose[:2], np.asarray(row["shift"]))
                new = pair_errors(heldout, packet.pose[:2], proposal.shift)
                validation["frozen_gain"] = float(np.median(old - new))
                if validation["frozen_gain"] < MIN_REPLACEMENT_GAIN:
                    continue
            boxes, indices, target_covariance = repair_output(ctx, view, row, proposal)
            if not len(boxes):
                continue
            outputs[source] = boxes
            row.update(
                state="repair",
                local_state="repair",
                repair_reason="m3_bias",
                retained=len(boxes),
                shift=proposal.shift.tolist(),
                repair_quality=validation.copy(),
                pose_covariance=proposal.covariance.tolist(),
                m3_target_covariance=target_covariance.tolist(),
                packet_indices=indices.tolist(),
            )

        return audit, tuple(
            outputs[source]
            for source, row in audit.items()
            if row["state"] != "isolate"
        )

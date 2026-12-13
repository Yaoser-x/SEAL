"""Causal ablations of spatial screening, kinematic veto, and box fusion."""

from collections import deque
from math import hypot, sqrt

import numpy as np
from scipy.special import erf

from .seal_v5 import (
    CHI2_95_2D,
    RAYLEIGH_MEDIAN,
    RIGID_DIM,
    SAFE_POS_M,
    SAFE_YAW_RAD,
    SEALv5,
    association,
    collect,
    cross_fit,
    difference,
    pose2,
    rotation,
    validated,
    within,
)


def spatial_evidence(ego, peer, offsets, sigma, origin, z_admit, z_reject):
    """Robust signed rigid correction and its uncertainty at the peer origin."""
    if len(offsets) < 2:
        return None
    points = peer[:, :2] - origin
    weight = 1 / sigma**2
    for _ in range(2):
        center = np.average(points, axis=0, weights=weight)
        tangent = (points - center) @ np.array([[0, 1], [-1, 0]])
        spread = np.sum(weight * np.sum(tangent**2, axis=1))
        # With less than one vehicle-length between anchors, yaw is weakly constrained.
        length = np.median((ego[:, 5] + peer[:, 5]) / 2)
        if 2 * np.max(np.linalg.norm(tangent, axis=1)) < length or spread <= 0:
            return None
        yaw = np.sum(weight * np.sum(tangent * offsets, axis=1)) / spread
        delta = np.average(
            offsets - points @ (rotation(yaw).T - np.eye(2)), axis=0, weights=weight
        )
        residual = offsets - delta - points @ (rotation(yaw).T - np.eye(2))
        norm = np.linalg.norm(residual, axis=1) / sigma
        weight = np.minimum(1, CHI2_95_2D / np.maximum(norm, 1e-12)) / sigma**2

    before = np.linalg.norm(offsets, axis=1) / sigma
    predicted = offsets - residual
    # One poorly matched anchor can never certify a two-anchor correction.
    agrees = (
        (norm <= z_admit) & (np.sum(predicted * offsets, axis=1) > 0) & (norm < before)
    )
    coherent = np.count_nonzero(agrees) > len(points) / 2
    scatter = float(np.median(np.linalg.norm(residual, axis=1))) / RAYLEIGH_MEDIAN
    scale = max(1.0, scatter / float(np.median(sigma)))
    yaw_sd = scale / sqrt(spread)
    pos_sd = hypot(scale / sqrt(float(weight.sum())), np.linalg.norm(center) * yaw_sd)
    # Spatial disagreement is measured on the observed support as well as at the origin.
    shift = np.r_[delta, yaw]
    return dict(
        shift=shift,
        pos_sd=pos_sd,
        yaw_sd=yaw_sd,
        coherent=coherent,
        contradiction=bool(coherent and np.median(before) > z_reject),
        max_error=float(np.max(before)),
        alignment_m=float(
            np.linalg.norm(np.median(predicted, axis=0)) / RAYLEIGH_MEDIAN
        ),
    )


class SEALv6(SEALv5):
    def __init__(self, *, m1=False, m2=False, m3=False, modes=True, **params):
        super().__init__(**params)
        self.m1, self.m2, self.m3, self.modes = m1, m2, m3, modes

    def register_plateau(self, state, sample):
        if self.modes:
            super().register_plateau(state, sample)

    def spatial_gate(self, state, sample, evidence):
        if not hasattr(state, "signed"):
            state.signed = deque()
            state.spatial_start = None
        while state.signed and sample - state.signed[0][0] >= self.window_ticks:
            state.signed.popleft()
        if evidence is not None:
            state.signed.append((sample, evidence))
            current = evidence["shift"]
            # A pair of independent captures must support the same direction.
            if len(state.signed) >= 2 and evidence["coherent"]:
                previous = state.signed[-2][1]
                supported = [old for _, old in state.signed if old["coherent"]]
                mean = np.mean([old["shift"] for old in supported], axis=0)
                # Track noise may be repeatable, so retain a one-capture uncertainty floor.
                pos_sd = max(
                    evidence["pos_sd"] / sqrt(2),
                    np.sqrt(sum(old["pos_sd"] ** 2 for old in supported))
                    / len(supported),
                )
                yaw_sd = max(
                    evidence["yaw_sd"] / sqrt(2),
                    np.sqrt(sum(old["yaw_sd"] ** 2 for old in supported))
                    / len(supported),
                )
                pos = (
                    current[:2] @ mean[:2] > 0
                    and hypot(*current[:2]) > SAFE_POS_M
                    and hypot(*mean[:2]) > SAFE_POS_M + CHI2_95_2D * pos_sd
                )
                yaw = (
                    current[2] * mean[2] > 0
                    and abs(current[2]) > SAFE_YAW_RAD
                    and abs(mean[2]) > SAFE_YAW_RAD + CHI2_95_2D * yaw_sd
                )
                conflict = (
                    previous["contradiction"]
                    and evidence["contradiction"]
                    and (
                        current[:2] @ previous["shift"][:2] > 0
                        or current[2] * previous["shift"][2] > 0
                    )
                )
                if conflict or (len(supported) >= 2 and (pos or yaw)):
                    if state.spatial_start is None:
                        state.spatial_start = state.signed[-2][0]
            if evidence["max_error"] <= self.z_admit and within(
                current, SAFE_POS_M, SAFE_YAW_RAD
            ):
                state.spatial_start = None
        elif not state.signed:
            state.spatial_start = None
        return state.spatial_start

    def decide(self, view, history, state):
        # The v5 decision order matters: spatial evidence must enter before committing an alarm.
        if not (self.m1 or self.m2 or self.m3):
            return super().decide(view, history, state)
        packet = view.packet
        sample = packet.sample
        ego, _ = history[sample]
        a, b = association(ego, view.boxes, self.sigma, self.z_reject)
        sigma = self.sigma * np.sqrt(ego[a, 5] * view.boxes[b, 5])
        offsets = ego[a, :2] - view.boxes[b, :2]
        pair_error = np.linalg.norm(offsets, axis=1) / sigma
        identity_error = float(np.median(pair_error)) if len(a) else None
        spatial_ok = identity_error is None or identity_error <= self.z_reject
        evidence = spatial_evidence(
            ego[a],
            view.boxes[b],
            offsets,
            sigma,
            packet.pose[:2],
            self.z_admit,
            self.z_reject,
        )
        spatial_start = self.spatial_gate(state, sample, evidence) if self.m1 else None
        strong_identity = (
            self.m2
            and evidence is not None
            and len(a) >= 2
            and evidence["max_error"] <= self.z_admit
            and identity_error <= self.z_admit / 2
            and within(evidence["shift"], SAFE_POS_M / 2, SAFE_YAW_RAD / 2)
            and spatial_start is None
            and not (state.suspicious or state.contradicted or state.coherent_offset)
        )
        previous_prior = state.prior
        score, comparable, settled, timing, scatter, transient = self.advance(
            state, sample, pose2(packet.pose), spatial_ok
        )
        raw_score = score
        veto = bool(strong_identity and score > 1)
        if veto:
            state.chord, state.prior = state.raw_chord, previous_prior
            state.transition = state.post_chord = state.excursion = None
            state.coherent_offset = state.suspicious = False
            score, settled, transient = 0.0, False, False
        jumped = score > 1.0
        if jumped:
            state.suspicious = True
            state.segment = sample

        start = max(state.segment, sample - self.window_ticks + 1)
        if spatial_start is not None and not jumped and not state.suspicious:
            start = max(start, spatial_start)
        nominal = float(np.median(state.nominal)) if state.nominal else CHI2_95_2D / 2
        zero = np.zeros(3)

        def evaluate(prior):
            return cross_fit(
                collect(view, history, start, prior, self.sigma, self.z_reject),
                sample,
                prior,
                self.length,
                self.sigma,
            )

        conflict = False
        if state.probation and len(a) >= 2 and not spatial_ok:
            if len(a) == 2:
                conflict = (
                    pair_error.min() > self.z_reject
                    and np.linalg.norm(offsets[0] - offsets[1])
                    <= self.z_admit * sigma.mean()
                )
            else:
                fit, check = evaluate(zero)
                conflict = fit is not None and validated(
                    check["geometry"], self.z_admit
                )
        if settled and not state.probation and not state.contradicted:
            self.register_plateau(state, sample)
        startup = state.probation
        if startup:
            state.contradicted |= conflict
            confirmed = not conflict and (
                (
                    len(a)
                    and (not state.contradicted or identity_error <= CHI2_95_2D / 2)
                )
                or (not len(a) and comparable and not state.contradicted)
            )
            if confirmed and not jumped:
                state.probation = state.suspicious = state.contradicted = False
                self.register_plateau(state, sample)

        prior = (
            state.prior.copy()
            if state.reference is None
            else difference(state.prior, state.reference)
        )
        returning = (
            state.reference is not None
            and not state.probation
            and not state.contradicted
            and within(prior, SAFE_POS_M / 2, SAFE_YAW_RAD / 2)
        )
        identity = (
            state.suspicious
            and not state.probation
            and len(a) >= 3
            and identity_error <= min(CHI2_95_2D, nominal)
        )
        if identity or (returning and settled):
            state.prior = (
                zero.copy() if state.reference is None else state.reference.copy()
            )
            prior = zero
            state.coherent_offset = False

        quality, reason, candidate = None, None, None
        ambiguous = False
        if spatial_start is not None or (
            not (returning or identity)
            and (
                state.suspicious
                or state.contradicted
                or (identity_error is not None and identity_error >= self.z_reject)
            )
        ):
            fit, stats = evaluate(prior)
            if fit is not None:
                temporal, geometry = stats["temporal"], stats["geometry"]
                if validated(temporal, self.z_admit):
                    candidate, quality, reason = prior, temporal, "temporal"
                geometric = validated(geometry, self.z_admit)
                ambiguous = (
                    geometric
                    and quality is not None
                    and not within(fit - prior, SAFE_POS_M / 2, SAFE_YAW_RAD / 2)
                )
                if (
                    geometric
                    and not ambiguous
                    and (
                        quality is None
                        or geometry["loss_drop"] - quality["loss_drop"] > RIGID_DIM / 2
                    )
                ):
                    candidate, quality, reason = fit, geometry, "geometry"
        elevated = (
            quality is not None
            and min(stats["identity"], stats["current_identity"]) >= self.z_reject
        )
        state.spatial_elevated = elevated
        state.suspicious = (state.suspicious and not (returning or identity)) or (
            elevated and quality["residual"] <= self.z_admit / 2
        )
        if (
            spatial_start is None
            and not (state.suspicious or state.contradicted)
            and identity_error is not None
            and identity_error <= CHI2_95_2D
        ):
            state.nominal.append(identity_error)

        # Keep the inherited decision and repair score on the same physical safety region.
        xy, yaw = scatter
        pos_mass = -np.expm1(-0.5 * (SAFE_POS_M / xy) ** 2) if xy else 1.0
        yaw_mass = erf(SAFE_YAW_RAD / (sqrt(2) * yaw)) if yaw else 1.0
        state.motion_confidence = float(pos_mass * yaw_mass)
        state.shift = zero
        fault = state.contradicted or state.suspicious or spatial_start is not None
        if fault and candidate is not None:
            state.decision, state.shift = "repair", candidate
        else:
            state.decision = (
                "isolate"
                if fault or transient or state.motion_confidence < 0.5
                else "retain"
            )
            reason, quality = None, None
        state.audit = dict(
            jumped=jumped,
            pose_innovation=raw_score,
            segment=state.segment,
            probation=state.probation,
            startup_checked=startup,
            startup_conflict=bool(conflict),
            sigma=self.sigma,
            nominal=nominal,
            timing_sigma_ms=1000 * timing,
            pose_sigma_m=xy,
            pose_sigma_yaw_deg=float(np.rad2deg(yaw)),
            motion_confidence=state.motion_confidence,
            ambiguous_repair=ambiguous,
            recurrent_identity=returning,
            geometric_identity=identity,
            repair_reason=reason,
            repair_quality=quality,
            spatial_alarm=spatial_start is not None,
            veto=veto,
            anchors=len(a),
            alignment_m=None if evidence is None else evidence["alignment_m"],
        )

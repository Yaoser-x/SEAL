"""SEAL v5. Causal pose continuity, cross-view verification and selective fusion."""

from collections import deque
from dataclasses import dataclass, field
from math import exp, floor, hypot, log, sqrt

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import erf

from .online import EMPTY, Tracker, apply_pose, rotation
from .protocol import DT, MAX_AGE_TICKS, MISREPAIR_DEG, MISREPAIR_M

MAX_AGE = DT * MAX_AGE_TICKS
PHYS_ACCEL_MPS2 = 5.0
PHYS_YAW_ACCEL_RADPS2 = 1.5
PHYS_POS_FLOOR_M = 0.055
PHYS_YAW_FLOOR_RAD = np.deg2rad(0.35)
SAFE_POS_M = MISREPAIR_M
SAFE_YAW_RAD = np.deg2rad(MISREPAIR_DEG)
CHI2_95_2D = sqrt(-2.0 * log(0.05))
CROSS_VIEW_BOX_FLOOR = 0.085
RAYLEIGH_MEDIAN = sqrt(2 * log(2))
NORMAL_MAD = 0.6744897501960817
RAYLEIGH_TO_CROSS = 2.0 / sqrt(log(2.0))
EVAL_IOU_MARGIN = 1.0 - sqrt(2.0 * 0.7 / (1.0 + 0.7))
RIGID_DIM = 3


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def pose2(pose):
    return np.array([pose[0], pose[1], np.deg2rad(pose[4])])


def difference(a, b):
    delta = a - b
    delta[2] = wrap(delta[2])
    return delta


def within(offset, radius, heading):
    return hypot(*offset[:2]) <= radius and abs(wrap(offset[2])) <= heading


def spacing(a, b):
    return float(
        np.linalg.norm(
            np.abs(np.spacing(a[:2].astype(np.float32)))
            + np.abs(np.spacing(b[:2].astype(np.float32)))
        )
    )


def association(ego, peer, sigma, z_reject):
    """Distance-first association with physical sanity bounds (no arbitrary 0.35/0.23 cost weights)."""
    if not len(ego) or not len(peer):
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    length = 0.5 * (ego[:, None, 5] + peer[None, :, 5])
    dist_l = np.linalg.norm(ego[:, None, :2] - peer[None, :, :2], axis=2) / length
    log_ratio = np.linalg.norm(np.log(ego[:, None, 4:6] / peer[None, :, 4:6]), axis=2)
    sin_yaw = np.abs(np.sin(ego[:, None, 6] - peer[None, :, 6]))
    # Physical sanity: size within factor 2 (ln 2), heading within 45 deg (sin 45 = sqrt(0.5))
    dist_gate = max(1.0, z_reject * 1.5 * sigma)
    valid = (dist_l <= dist_gate) & (log_ratio < log(2.0)) & (sin_yaw < sqrt(0.5))
    a, b = linear_sum_assignment(np.where(valid, dist_l, 1e5))
    return a[valid[a, b]], b[valid[a, b]]


def collect(view, history, start, prior, sigma, z_reject):
    evidence = []
    for packet, boxes, _ in view.prior:
        if packet.sample < start:
            continue
        ego, ids = history[packet.sample]
        origin = packet.pose[:2]
        moved = apply_pose(boxes, origin, prior)
        a, b = association(ego, moved, sigma, z_reject)
        if len(a):
            evidence.append(
                (
                    ids[a],
                    np.full(len(a), packet.sample),
                    moved[b, :2] - origin - prior[:2],
                    ego[a, :2] - moved[b, :2],
                    ego[a, :2] - boxes[b, :2],
                    sigma * np.sqrt(ego[a, 5] * boxes[b, 5]),
                )
            )
    if evidence:
        return tuple(np.concatenate(cols) for cols in zip(*evidence))
    return None


def cross_fit(evidence, sample, prior, length, sigma_b):
    """Physical SE(2) Huber-ridge with 2-sigma physical observability guard and LOTO validation."""
    diag = dict(
        anchors=0,
        anchor_frames=0,
        current_anchors=0,
        max_std_pos=float("inf"),
        max_std_yaw_deg=float("inf"),
    )
    if evidence is None:
        return None, diag
    ids, samples, offsets, residual, uncorrected, sigma = evidence
    tracks, groups, counts = np.unique(ids, return_inverse=True, return_counts=True)
    current = samples == sample
    diag.update(
        anchors=len(tracks),
        anchor_frames=len(np.unique(samples)),
        current_anchors=int(current.sum()),
    )
    if len(tracks) < 3 or not current.any():
        return None, diag

    # Physical SE(2) coordinates (dx [m], dy [m], dyaw [rad]) -- no arbitrary 4*length lever
    design = np.zeros((len(ids), 2, 3))
    design[:, 0, 0] = 1.0
    design[:, 1, 1] = 1.0
    design[:, 0, 2] = -offsets[:, 1]
    design[:, 1, 2] = offsets[:, 0]

    weight = 1.0 / (counts[groups] * (sigma**2))
    lhs = np.einsum("nia,nib,n->nab", design, design, weight)
    group_lhs = np.zeros((len(tracks), 3, 3))
    np.add.at(group_lhs, groups, lhs)
    total_lhs = group_lhs.sum(axis=0)
    fold_lhs = total_lhs - group_lhs

    # Physical observability guard directly from the safety spec (0.5 m, 2 deg):
    # Require unregularized LOTO std <= 0.50 m (pos) and <= 2.0 deg (yaw) on every fold.
    # (Notice: sigma_b already includes ~2x inflation, so std <= SAFE_POS_M / SAFE_YAW_RAD in this unit.)
    max_std_pos = 0.0
    max_std_yaw = 0.0
    for k in range(len(tracks)):
        H = fold_lhs[k]
        eigs = np.linalg.eigvalsh(H)
        if eigs[0] <= 1e-10:
            return None, diag
        cov = np.linalg.inv(H)
        pos_var = float(np.max(np.linalg.eigvalsh(cov[:2, :2])))
        yaw_var = float(cov[2, 2])
        if pos_var < 0.0 or yaw_var < 0.0:
            return None, diag
        max_std_pos = max(max_std_pos, sqrt(pos_var))
        max_std_yaw = max(max_std_yaw, sqrt(yaw_var))

    diag["max_std_pos"] = max_std_pos
    diag["max_std_yaw_deg"] = float(np.rad2deg(max_std_yaw))
    if max_std_pos > SAFE_POS_M or max_std_yaw > SAFE_YAW_RAD:
        return None, diag

    # Physical Gaussian prior precision tied directly to box scale and safety yaw scale
    pos_prior_sd = CHI2_95_2D * sigma_b * length
    yaw_prior_sd = 2.0 * SAFE_YAW_RAD
    ridge = np.diag(
        [1.0 / (pos_prior_sd**2), 1.0 / (pos_prior_sd**2), 1.0 / (yaw_prior_sd**2)]
    )

    def huber(mask):
        a, r, s, w = design[mask], residual[mask], sigma[mask], weight[mask]
        est = np.zeros(3)
        for _ in range(2):
            std_r = np.linalg.norm(r - a @ est, axis=1) / s
            mass = w * np.minimum(1.0, CHI2_95_2D / np.maximum(std_r, 1e-12))
            est = np.linalg.solve(
                np.einsum("nia,nib,n->ab", a, a, mass) + ridge,
                np.einsum("nia,ni,n->a", a, r, mass),
            )
        return est

    shift = huber(np.ones(len(ids), dtype=bool))
    val_shift = np.array([huber(groups != k) for k in range(len(tracks))])[groups]

    angle = val_shift[:, 2]
    c, s = np.cos(angle), np.sin(angle)
    x, y = offsets.T
    moved = (
        np.column_stack(((c - 1.0) * x - s * y, s * x + (c - 1.0) * y))
        + val_shift[:, :2]
    )

    heldout = np.linalg.norm(residual - moved, axis=1) / sigma
    identity = np.linalg.norm(uncorrected, axis=1) / sigma
    temporal = np.linalg.norm(residual, axis=1) / sigma

    by_track = [groups == i for i in range(len(tracks))]
    before_track = np.array([np.median(identity[g]) for g in by_track])
    before_current = float(np.median(identity[current]))
    before = float(np.median(before_track))

    def quality(after):
        after_track = np.array([np.median(after[g]) for g in by_track])
        delta = before_track - after_track

        # Track-level LOTO Huber loss drop (parameter-free alternative to relative_gain=0.20 + agreement=0.75)
        def hloss(z):
            return np.where(
                z <= CHI2_95_2D, 0.5 * z * z, CHI2_95_2D * (z - 0.5 * CHI2_95_2D)
            )

        loss_drop = float(np.sum(hloss(before_track) - hloss(after_track)))
        return dict(
            residual=float(np.median(after_track)),
            current_residual=float(np.median(after[current])),
            loss_drop=loss_drop,
            current_gain=float(np.median((identity - after)[current])),
            agreement=float(np.mean(delta > 0)),
        )

    diag.update(
        identity=before,
        current_identity=before_current,
        geometry=quality(heldout),
        temporal=quality(temporal),
    )
    return prior + shift, diag


def validated(stat, z_admit):
    """Parameter-free LOTO validation given only z_admit."""
    return (
        max(stat["residual"], stat["current_residual"]) <= z_admit
        and stat["current_gain"] >= 0.0
        and stat["loss_drop"] > RIGID_DIM / 2
        and stat["agreement"] > 0.5
    )


@dataclass
class Chord:
    velocity: np.ndarray
    interval: float
    quantization: float


@dataclass
class Transition:
    sample: int
    pose: np.ndarray
    chord: Chord
    prior: np.ndarray
    elapsed: float
    prediction: np.ndarray
    innovation: np.ndarray
    suspicious: bool


@dataclass
class Excursion:
    center_time: float
    center_pose: np.ndarray
    velocity: np.ndarray
    count: int
    time_information: float
    sample: int
    error: np.ndarray


@dataclass
class Source:
    segment: int
    sample: int = -1
    last_available: int = -1
    pose: np.ndarray = None
    chord: Chord = None
    raw_chord: Chord = None
    post_chord: Chord = None
    transition: Transition = None
    prior: np.ndarray = field(default_factory=lambda: np.zeros(3))
    modes: list = field(default_factory=list)
    reference: np.ndarray = None
    nominal: deque = field(default_factory=lambda: deque(maxlen=32))
    curvature: deque = field(default_factory=deque)
    poses: deque = field(default_factory=deque)
    excursion: Excursion = None
    coherent_offset: bool = False
    timing_mass: float = 0.0
    timing_energy: float = 0.0
    timing_sample: int = -1
    probation: bool = True
    contradicted: bool = False
    suspicious: bool = False
    spatial_elevated: bool = False
    decision: str = "isolate"
    shift: np.ndarray = field(default_factory=lambda: np.zeros(3))
    motion_confidence: float = 1.0
    audit: dict = field(default_factory=dict)


class SEALv5:
    """Four shared parameters. One state per continuously available source."""

    def __init__(self, window_s=0.7, z_admit=1.9, z_reject=3.2, timing_prior_s=0.020):
        self.window_s = window_s
        self.window_ticks = floor(window_s / DT + 1e-12)
        self.calibration_ticks = self.window_ticks + MAX_AGE_TICKS
        self.z_admit = z_admit
        self.z_reject = z_reject
        self.timing_prior_s = timing_prior_s
        self.source = {}
        self.prev_tick = None
        self.jitter = deque(maxlen=1024)
        self.tracks = {}
        self.sigma = CROSS_VIEW_BOX_FLOOR
        self.length = 4.0

    def calibrate(self, tick, ego, ids):
        if len(ego):
            self.length = float(np.median(ego[:, 5]))
        self.tracks = {
            t: r for t, r in self.tracks.items() if tick - r[0] <= self.window_ticks
        }
        for track, box in zip(ids, ego):
            prev = self.tracks.get(track)
            vel = None
            if prev is not None:
                old_tick, center, old_vel = prev
                elapsed = tick - old_tick
                if elapsed > 0:
                    delta = box[:2] - center
                    vel = delta / elapsed
                    if old_vel is not None:
                        self.jitter.append(hypot(*(delta - elapsed * old_vel)) / box[5])
                        vel = (vel + old_vel) / 2.0
            self.tracks[track] = (tick, box[:2].copy(), vel)
        if self.jitter:
            self.sigma = max(
                CROSS_VIEW_BOX_FLOOR, RAYLEIGH_TO_CROSS * float(np.median(self.jitter))
            )

    def pose_scatter(self, state, sample):
        """Estimate white measurement noise from centered, alternating curvature."""
        while (
            state.curvature and sample - state.curvature[0][0] > self.calibration_ticks
        ):
            state.curvature.popleft()
        if len(state.curvature) < RIGID_DIM + 2:
            return (0.0, 0.0), False
        residual = np.asarray([value for _, value in state.curvature])
        residual -= np.median(residual, axis=0)
        xy = float(np.median(np.linalg.norm(residual[:, :2], axis=1))) / RAYLEIGH_MEDIAN
        yaw = float(np.median(np.abs(residual[:, 2]))) / NORMAL_MAD
        alternating = np.sum(residual[:-1] * residual[1:], axis=0)
        # A single discontinuity affects at most two adjacent curvatures.
        oscillates = (xy > PHYS_POS_FLOOR_M and sum(alternating[:2]) < 0) or (
            yaw > PHYS_YAW_FLOOR_RAD and alternating[2] < 0
        )
        return (xy, yaw), bool(oscillates)

    @staticmethod
    def trajectory(state, sample):
        """Local linear regression using only earlier captures, with unwrapped yaw."""
        ticks = np.asarray([tick for tick, _ in state.poses])
        time = DT * (ticks - sample)
        poses = np.array([pose for _, pose in state.poses])
        origin = poses[-1].copy()
        poses -= origin
        poses[:, 2] = wrap(poses[:, 2])
        centered = time - time.mean()
        information = float(centered @ centered)
        velocity = centered @ poses / information
        return Excursion(
            DT * sample + time.mean(),
            origin + poses.mean(axis=0),
            velocity,
            len(time),
            information,
            sample,
            None,
        )

    @staticmethod
    def envelope(error, chord, current, timing, scatter):
        elapsed = current.interval
        ratio = elapsed / chord.interval
        moment = elapsed * (elapsed + chord.interval) / 2
        sampling_gain = sqrt(1 + (1 + ratio) ** 2 + ratio**2)
        p_noise = min(SAFE_POS_M / 2, CHI2_95_2D * sampling_gain * scatter[0])
        y_noise = min(SAFE_YAW_RAD / 2, CHI2_95_2D * sampling_gain * scatter[1])
        position = hypot(
            PHYS_POS_FLOOR_M
            + current.quantization
            + chord.quantization * ratio
            + PHYS_ACCEL_MPS2 * moment,
            p_noise,
        )
        heading = hypot(PHYS_YAW_FLOOR_RAD + PHYS_YAW_ACCEL_RADPS2 * moment, y_noise)
        vx, vy, omega = chord.velocity
        speed = hypot(vx, vy)
        x, y, yaw = error
        if speed:
            along, across = (x * vx + y * vy) / speed, (y * vx - x * vy) / speed
            planar = hypot(along / hypot(position, timing * speed), across / position)
            yaw = wrap(yaw - omega * np.clip(along / speed, -timing, timing))
        else:
            planar = hypot(x, y) / position
        return max(planar, abs(yaw) / heading)

    def timing_update(self, state, error, chord, weight_chord, current, sample):
        speed_sq = float(chord.velocity[:2] @ chord.velocity[:2])
        if not speed_sq:
            return
        t = float(error[:2] @ chord.velocity[:2] / speed_sq)
        orthogonal = difference(error, t * chord.velocity)
        if self.envelope(orthogonal, weight_chord, current, 0.0, (0.0, 0.0)) > 1:
            return
        physical = (
            PHYS_POS_FLOOR_M
            + PHYS_ACCEL_MPS2
            * current.interval
            * (current.interval + weight_chord.interval)
            / 2
        )
        s0 = self.timing_prior_s
        mass = speed_sq / (speed_sq * s0**2 + physical**2)
        mass *= min(1.0, CHI2_95_2D * s0 / max(abs(t), 1e-12)) ** 2
        decay = exp(-DT * (sample - state.timing_sample) * -log(0.95) / DT)
        state.timing_mass = decay * state.timing_mass + mass
        state.timing_energy = decay * state.timing_energy + mass * t**2
        state.timing_sample = sample

    def advance(self, state, sample, reported, spatial_ok):
        scatter, oscillates = self.pose_scatter(state, sample)
        # Evaluate current pose with the previous scatter estimate. A step cannot
        # make its own gate wider. The hard component of the gate stays bounded.
        timing = sqrt(
            (4 * self.timing_prior_s**2 + state.timing_energy) / (4 + state.timing_mass)
        )
        comparable = state.chord is not None
        score, settled, returned, transient = 0.0, False, False, False
        while state.poses and sample - state.poses[0][0] > self.calibration_ticks:
            state.poses.popleft()
        if state.pose is not None:
            elapsed = DT * (sample - state.sample)
            delta = difference(reported, state.pose)
            current = Chord(delta / elapsed, elapsed, spacing(reported, state.pose))
            if comparable:
                reference = state.chord
                prediction = reference.velocity * elapsed
                error = difference(delta, prediction)
                score = self.envelope(error, reference, current, timing, scatter)
                if score > 1 and state.post_chord is not None:
                    reference = state.post_chord
                    prediction = reference.velocity * elapsed
                    error = difference(delta, prediction)
                    score = self.envelope(error, reference, current, timing, scatter)

                event = state.transition
                testing_noise = (
                    (oscillates or state.excursion is not None)
                    and len(state.poses) >= RIGID_DIM
                    and spatial_ok
                    and not (state.contradicted or state.coherent_offset)
                )
                if testing_noise:
                    previous = state.excursion
                    model = (
                        previous
                        if previous is not None
                        else self.trajectory(state, sample)
                    )
                    age = DT * sample - model.center_time
                    expected = model.center_pose + age * model.velocity
                    net = difference(reported, expected)
                    excess = not within(net, SAFE_POS_M, SAFE_YAW_RAD)
                    noise = CHI2_95_2D * np.asarray(scatter)
                    margin = noise * sqrt(
                        1 + 1 / model.count + age**2 / model.time_information
                    )
                    mean = net
                    # A yaw step with independent support in the raw chord
                    # need not wait for a second observation.
                    coherent = (
                        abs(net[2]) > SAFE_YAW_RAD + margin[1]
                        and abs(error[2]) > SAFE_YAW_RAD + margin[1]
                        and net[2] * error[2] > 0
                    )
                    if excess and previous is not None:
                        old = previous.error
                        # The mean must clear the safety region with a one-sided
                        # 95% margin before correlated test frames establish a bias.
                        mean = (net + old) / 2
                        mid_age = age - DT * (sample - model.sample) / 2
                        margin = noise * sqrt(
                            0.5 + 1 / model.count + mid_age**2 / model.time_information
                        )
                        coherent = coherent or (
                            (
                                net[:2] @ old[:2] > 0
                                and hypot(*mean[:2]) > SAFE_POS_M + margin[0]
                            )
                            or (
                                net[2] * old[2] > 0
                                and abs(mean[2]) > SAFE_YAW_RAD + margin[1]
                            )
                        )
                    transient = excess
                    # Current-frame admission and persistent bias use the same
                    # trajectory. Keep it fixed until this excursion is resolved.
                    state.excursion = None
                    if excess and previous is None and not coherent:
                        model.error = net
                        state.excursion = model
                    if not state.spatial_elevated:
                        nominal = (
                            np.zeros(3) if state.reference is None else state.reference
                        )
                        state.prior = (
                            difference(nominal, mean) if coherent else nominal.copy()
                        )
                        state.coherent_offset = state.suspicious = coherent
                        state.transition = state.post_chord = None
                        state.chord = current
                        returned, score = True, float(coherent) * (1 + CHI2_95_2D)
                        settled = coherent
                else:
                    state.excursion = None
                if (
                    not returned
                    and event is not None
                    and event.sample == state.sample
                    and spatial_ok
                    and not state.contradicted
                ):
                    gap = elapsed + event.elapsed
                    net = difference(
                        difference(reported, event.pose), event.chord.velocity * gap
                    )
                    # An opposing excursion can restore the pre-change path within
                    # the half-safety equivalence region, even during warm-up.
                    scale = np.array([SAFE_POS_M, SAFE_POS_M, SAFE_YAW_RAD])
                    returned = (
                        within(net, SAFE_POS_M / 2, SAFE_YAW_RAD / 2)
                        and np.linalg.norm(net / scale)
                        <= np.linalg.norm(event.innovation / scale) / 2
                    )
                    if returned:
                        chord = Chord(
                            difference(reported, event.pose) / gap,
                            gap,
                            spacing(reported, event.pose),
                        )
                        state.chord, state.prior = chord, event.prior
                        state.transition = state.post_chord = None
                        state.suspicious = event.suspicious
                        score = 0.0
                if not returned and score > 1:
                    state.transition = Transition(
                        sample,
                        state.pose,
                        reference,
                        state.prior.copy(),
                        elapsed,
                        prediction,
                        error,
                        state.suspicious,
                    )
                    state.prior = difference(state.prior, error)
                    if event is not None:
                        state.post_chord = current
                    state.chord = reference
                elif not returned:
                    if event is not None:
                        w = (event.elapsed + event.chord.interval) / (
                            2 * event.elapsed + event.chord.interval + current.interval
                        )
                        bridge = event.elapsed * (
                            (1 - w) * event.chord.velocity + w * current.velocity
                        )
                        state.prior = difference(state.prior, event.prediction - bridge)
                        settled = True
                    state.chord = current
                    state.transition = state.post_chord = None
                if (
                    spatial_ok
                    and not (state.contradicted or state.spatial_elevated)
                    and state.raw_chord is not None
                ):
                    raw = state.raw_chord
                    curvature = difference(delta, elapsed * raw.velocity)
                    ratio = elapsed / raw.interval
                    gain = sqrt(1 + (1 + ratio) ** 2 + ratio**2)
                    state.curvature.append((sample, curvature / gain))
                    self.timing_update(
                        state, curvature, state.chord, raw, current, sample
                    )
            else:
                state.chord = current
            state.raw_chord = current
        state.pose, state.sample = reported, sample
        state.poses.append((sample, reported))
        return score, comparable, settled, timing, scatter, transient

    def register_plateau(self, state, sample):
        """Two visits separated by packet lifetime verify a recurrent pose plateau."""
        if state.reference is not None:
            return
        for center, first in state.modes:
            if within(state.prior - center, SAFE_POS_M / 2, SAFE_YAW_RAD / 2):
                if sample - first > MAX_AGE_TICKS:
                    state.reference = difference(
                        center, -0.5 * difference(state.prior, center)
                    )
                return
        state.modes.append((state.prior.copy(), sample))

    def decide(self, view, history, state):
        sample = view.packet.sample
        ego, _ = history[sample]
        a, b = association(ego, view.boxes, self.sigma, self.z_reject)
        sigma = self.sigma * np.sqrt(ego[a, 5] * view.boxes[b, 5])
        offsets = ego[a, :2] - view.boxes[b, :2]
        pair_error = np.linalg.norm(offsets, axis=1) / sigma
        identity_error = float(np.median(pair_error)) if len(a) else None
        spatial_ok = identity_error is None or identity_error <= self.z_reject

        score, comparable, settled, timing, scatter, transient = self.advance(
            state, sample, pose2(view.packet.pose), spatial_ok
        )
        jumped = score > 1.0
        if jumped:
            state.suspicious = True
            state.segment = sample

        start = max(state.segment, sample - self.window_ticks + 1)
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

        elevated_limit = self.z_reject
        quality, reason, candidate = None, None, None
        ambiguous = False
        if not (returning or identity) and (
            state.suspicious
            or state.contradicted
            or (identity_error is not None and identity_error >= elevated_limit)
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
            and min(stats["identity"], stats["current_identity"]) >= elevated_limit
        )
        state.spatial_elevated = elevated
        state.suspicious = (state.suspicious and not (returning or identity)) or (
            elevated and quality["residual"] <= self.z_admit / 2
        )
        if (
            not (state.suspicious or state.contradicted)
            and identity_error is not None
            and identity_error <= CHI2_95_2D
        ):
            state.nominal.append(identity_error)

        # Posterior safety mass of a zero-mean planar/yaw measurement error.
        xy, yaw = scatter
        pos_mass = -np.expm1(-0.5 * (SAFE_POS_M / xy) ** 2) if xy else 1.0
        yaw_mass = erf(SAFE_YAW_RAD / (sqrt(2) * yaw)) if yaw else 1.0
        state.motion_confidence = float(pos_mass * yaw_mass)
        state.shift = zero
        fault = state.contradicted or state.suspicious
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
            pose_innovation=score,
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
        )

    def __call__(self, tick, ego, own_history, views):
        self.calibrate(tick, ego, own_history[tick][1])
        for view in views:
            packet = view.packet
            state = self.source.get(packet.source)
            if (
                state is None
                or packet.sample - state.sample > MAX_AGE_TICKS
                or state.last_available != self.prev_tick
            ):
                state = self.source[packet.source] = Source(segment=packet.sample)
            state.last_available = tick
            if packet.sample > state.sample:
                self.decide(view, own_history, state)
        self.prev_tick = tick

        has_identity = any(
            self.source[v.packet.source].decision == "retain" for v in views
        )
        accepted, audit = [], {}
        for view in views:
            packet = view.packet
            state = self.source[packet.source]
            decision, move, diag = state.decision, state.shift, state.audit.copy()
            if (
                decision == "repair"
                and not has_identity
                and (
                    diag["ambiguous_repair"]
                    or (
                        state.reference is None
                        and diag["repair_quality"]["current_residual"]
                        > self.z_admit / 2
                    )
                )
            ):
                decision, move = "isolate", np.zeros(3)
                diag.update(repair_reason=None, repair_quality=None)
            output = EMPTY
            if decision != "isolate":
                output = apply_pose(view.boxes, packet.pose[:2], move)
                age = DT * (tick - packet.sample)
                if age:
                    velocity = view.speed @ rotation(move[2]).T
                    if view.prior[0][0].sample < state.segment:
                        tracker = Tracker()
                        for past, projected, _ in view.prior:
                            if past.sample >= state.segment:
                                _, velocity = tracker.update(
                                    past.sample,
                                    apply_pose(projected, past.pose[:2], move),
                                )
                    output = view.extrapolate(tick, boxes=output, speed=velocity)
                    output[:, 7] /= 1 + (age / MAX_AGE) ** 2 / 2
                if decision == "repair":
                    err = diag["repair_quality"]["residual"]
                    if (
                        state.reference is not None
                        and diag["repair_reason"] == "temporal"
                    ):
                        err = sqrt(max(0.0, err**2 - diag["nominal"] ** 2))
                    spread = np.maximum(
                        err * diag["sigma"] * output[:, 5] / sqrt(log(2.0)), 1e-12
                    )
                    output[:, 7] *= np.maximum(
                        0.1,
                        np.prod(
                            erf(EVAL_IOU_MARGIN * output[:, 4:6] / spread[:, None]),
                            axis=1,
                        ),
                    )
                    if state.reference is None:
                        _, known = association(ego, output, self.sigma, self.z_reject)
                        output = np.delete(output, known, axis=0)
                else:
                    output[:, 7] *= state.motion_confidence
                accepted.append(output)
            audit[packet.source] = dict(
                diag,
                state=decision,
                local_state=state.decision,
                packet=packet.key,
                sample=packet.sample,
                shift=move.tolist(),
                retained=len(output),
                anchored=state.reference is not None,
            )
        return accepted, audit

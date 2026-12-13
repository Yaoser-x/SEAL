import hashlib
from collections import defaultdict
from struct import Struct
from types import SimpleNamespace

from .online import Packet, Tracker, from_history, project
from .protocol import PERIOD_MS

HEADER = Struct("<4sHHIHBB6f")
PRIMARY = "Single-Faulty-Peer + Delay"
RAMP = "Ramp Drift + Delay"
ALL_FAULTY = "All-Faulty"
RAMP_TRANSLATION = 1.5
RAMP_YAW = 6.0
RAMP_START = 20


def scene_code(scene):
    return int.from_bytes(hashlib.sha256(scene.encode()).digest()[:4], "little")


class Traffic:
    def __init__(self, cap, binary=None, ledger=None):
        self.cap, self.binary, self.ledger = cap, binary, ledger
        self.key = 0

    def send(self, frame, source, pose, seed, condition, delay, fault, timing_ms, skew):
        ego, sample = frame["ego"], frame["time"]
        sent = sample * PERIOD_MS
        capacity = self.cap // (len(frame["roster"]) - 1)
        proposals = np.asarray(frame["agents"][source]["boxes"], dtype=float).reshape(
            -1, 8
        )
        pick = np.argsort(-proposals[:, 7], kind="stable")[
            : max(0, (capacity - HEADER.size) // 32)
        ]
        payload = HEADER.pack(
            b"C3P1", int(source), int(ego), sent, len(pick), 1, 0, *pose
        )
        payload += proposals[pick].astype("<f4").tobytes()
        assert len(payload) <= capacity
        decoded = (
            np.frombuffer(payload, "<f4", offset=HEADER.size)
            .reshape(-1, 8)
            .astype(float)
        )
        if self.binary is not None:
            self.ledger.writerow(
                dict(
                    key=self.key,
                    scene=frame["scene"],
                    seed=seed,
                    condition=condition,
                    tick=sample,
                    source=source,
                    ego=ego,
                    send_ms=sent,
                    arrival_ms=sent + delay,
                    bytes=len(payload),
                    offset=self.binary.tell(),
                    sha256=hashlib.sha256(payload).hexdigest(),
                    dx=fault[0],
                    dy=fault[1],
                    dyaw_deg=fault[2],
                    jitter_ms=timing_ms,
                    jitter_dx=skew[0],
                    jitter_dy=skew[1],
                    jitter_dyaw_deg=skew[2],
                )
            )
            self.binary.write(payload)
        packet = Packet(
            source,
            sample,
            sent + delay,
            np.asarray(HEADER.unpack_from(payload)[-6:], dtype=float),
            decoded,
            self.key,
        )
        self.key += 1
        return packet


def _schedule(frames, seed, condition, traffic, domain, scenario):
    first, last = frames[0]["time"], frames[-1]["time"]
    scene = frames[0]["scene"]
    stamp = scene_code(scene)
    bias, delays, chosen = disturbance(
        f"v2v_{stamp}_00_00" if domain == "v2v4real" else scene, frames, seed
    )
    if condition == RAMP:
        source = next(iter(chosen[first]), None)
        rng = np.random.default_rng(np.random.SeedSequence([seed, 215]))
        direction = rng.uniform(-np.pi, np.pi)
        full = np.array(
            [
                RAMP_TRANSLATION * np.cos(direction),
                RAMP_TRANSLATION * np.sin(direction),
                RAMP_YAW * rng.choice((-1, 1)),
            ]
        )
    jitter = np.random.default_rng(np.random.SeedSequence([seed, stamp, 47131]))
    previous = {}
    queue, clean, faults = [], {}, {}
    for frame in frames:
        tick = frame["time"]
        for peer, agent in frame["agents"].items():
            if peer == frame["ego"]:
                continue
            pose = np.asarray(agent["pose"], dtype=float)
            delta = np.zeros(3)
            if condition == RAMP and peer == source:
                delta = full * max(
                    0.0, (tick - first - RAMP_START) / max(1, last - first - RAMP_START)
                )
            elif condition == ALL_FAULTY or (
                condition in ("Drift-only", PRIMARY)
                and peer in chosen[tick]
                and (
                    domain != "v2v4real"
                    or condition != PRIMARY
                    or ((tick - first) // BLOCK_TICKS) % 2
                )
            ):
                delta = np.asarray(bias[tick // BLOCK_TICKS, peer])
                if scenario.fault_m:
                    delta = np.r_[
                        delta[:2] * (scenario.fault_m / np.linalg.norm(delta[:2])),
                        np.copysign(4 * scenario.fault_m, delta[2]),
                    ]
            skew = np.zeros(3)
            clock_error = 0.0
            if scenario.jitter_ms:
                clock_error = float(jitter.standard_normal() * scenario.jitter_ms)
                if peer in previous:
                    earlier, old_pose = previous[peer]
                    change = pose[[0, 1, 4]] - old_pose[[0, 1, 4]]
                    change[2] = (change[2] + 180) % 360 - 180
                    skew = change * (clock_error / ((tick - earlier) * PERIOD_MS))
                previous[peer] = (tick, pose)
            reported = pose.copy()
            reported[[0, 1, 4]] += delta + skew
            delay = 0 if condition in ("Clean", "Drift-only") else delays[tick, peer]
            packet = traffic.send(
                frame, peer, reported, seed, condition, delay, delta, clock_error, skew
            )
            queue.append(packet)
            clean[packet.key] = pose
            faults[packet.key] = bool(delta.any())
    return sorted(queue, key=lambda p: (p.arrival_ms, p.key)), clean, faults


def boxes(agent):
    return np.asarray(agent["boxes"], dtype=float).reshape(-1, 8)


def disturbance(scene, frames, seed):
    _, clock = scene.rsplit("_", 3)[0], scene.rsplit("_", 3)[1:]
    stamp = int("".join(clock))
    rng = np.random.default_rng(np.random.SeedSequence([seed, stamp]))
    peers = [cav for cav in frames[0]["roster"] if cav != frames[0]["ego"]]
    slots = len(peers)
    bias = {}
    delays = {}
    bad = {}
    phase = int(rng.integers(slots))
    for frame in frames:
        tick = frame["time"]
        block = tick // 20
        active = [c for c in peers if c in frame["agents"]]
        selected = peers[(block + phase) % slots]
        bad[tick] = {selected} if selected in active else set(active[:1])
        for peer in peers:
            if (block, peer) not in bias:
                length = rng.uniform(0.5, 1.5)
                direction = rng.uniform(-np.pi, np.pi)
                angle = rng.uniform(2.0, 6.0) * rng.choice((-1, 1))
                bias[block, peer] = [
                    length * np.cos(direction),
                    length * np.sin(direction),
                    angle,
                ]
            delays[tick, peer] = int(rng.choice((0, 100, 200, 400)))
    return bias, delays, bad


def state_at(frames, queue):
    tracker = Tracker()
    own_history = {}
    source_history = defaultdict(dict)
    cursor = 0
    for frame in frames:
        tick = frame["time"]
        deadline = 100 * tick + 1
        own = frame["agents"][frame["ego"]]
        pose = np.asarray(own["pose"], dtype=float)
        ego = project(boxes(own), pose)
        ids, _ = tracker.update(tick, ego)
        own_history[tick] = (ego, ids)
        arrivals = []
        while cursor < len(queue) and queue[cursor].arrival_ms < deadline:
            packet = queue[cursor]
            source_history[packet.source][packet.sample] = packet
            arrivals.append(packet.key)
            cursor += 1
        views = [from_history(history, tick) for history in source_history.values()]
        yield (
            frame,
            pose,
            ego,
            own_history,
            source_history,
            [v for v in views if v is not None],
            arrivals,
        )


from math import ceil

import numpy as np

from .online import rotation
from .protocol import BLOCK_TICKS, MISREPAIR_DEG, MISREPAIR_M

STARTUP = "Startup Bias"
WALK = "Random Walk"
AR1 = "AR(1)"
NON_RECURRENT = "Non-Recurrent Bias"
NEW_CONDITIONS = (STARTUP, WALK, AR1, NON_RECURRENT)

AR_COEFFICIENT = 0.80
AR_INNOVATION = np.array([0.09, 0.075, 0.36])
WALK_STEP = np.array([0.07, 0.07, 0.30])
WALK_LIMIT = np.array([0.40, 0.40, 1.80])
FAULT_CENTER = np.array([1.0, 0.0, 4.0])
PLATEAU_HEADINGS = 24
PLATEAU_YAW_DEG = (-5.5, -4.0, -2.5, 2.5, 4.0, 5.5)
PLATEAU_RADIUS_M = 1.15


def setup(clip, seed, domain):
    scene = clip[0]["scene"]
    stamp = scene_code(scene)
    disturbance_scene = f"v2v_{stamp}_00_00" if domain == "v2v4real" else scene
    _, delays, chosen = disturbance(disturbance_scene, clip, seed)
    for frame in clip:
        tick = frame["time"]
        if chosen[tick]:
            return next(iter(chosen[tick])), tick, stamp, delays
    return None, clip[0]["time"], stamp, delays


def plateau_timing(ticks):
    states = PLATEAU_HEADINGS * len(PLATEAU_YAW_DEG)
    width = max(BLOCK_TICKS, ceil(ticks / states))
    return width, ceil(ticks / width)


def profile(seed, stamp, condition, ticks):
    """Return offsets at 100 ms intervals, with translation in metres and yaw in degrees."""
    condition_id = NEW_CONDITIONS.index(condition)
    location_rng = np.random.default_rng(np.random.SeedSequence([seed, stamp, 120913]))
    direction = location_rng.uniform(-np.pi, np.pi)
    chirality = float(location_rng.choice((-1, 1)))
    rng = np.random.default_rng(
        np.random.SeedSequence([seed, stamp, 121058, condition_id])
    )

    offsets = np.tile(FAULT_CENTER, (ticks, 1))
    if condition == WALK:
        walk = np.zeros(3)
        for tick in range(1, ticks):
            proposal = walk + rng.normal(scale=WALK_STEP)
            # Reflect the proposed increment at the boundary of the fixed bias band.
            remainder = (proposal + WALK_LIMIT) % (4 * WALK_LIMIT)
            walk = np.where(
                remainder <= 2 * WALK_LIMIT,
                remainder - WALK_LIMIT,
                3 * WALK_LIMIT - remainder,
            )
            offsets[tick] += walk
    elif condition == AR1:
        process = np.zeros(3)
        for _ in range(64):
            process = AR_COEFFICIENT * process + rng.uniform(
                -AR_INNOVATION, AR_INNOVATION
            )
        for tick in range(ticks):
            offsets[tick] += process
            process = AR_COEFFICIENT * process + rng.uniform(
                -AR_INNOVATION, AR_INNOVATION
            )
    elif condition == NON_RECURRENT:
        width, count = plateau_timing(ticks)
        states = rng.permutation(PLATEAU_HEADINGS * len(PLATEAU_YAW_DEG))[:count]
        angles = 2 * np.pi * (states % PLATEAU_HEADINGS) / PLATEAU_HEADINGS
        yaw = np.asarray(PLATEAU_YAW_DEG)[states // PLATEAU_HEADINGS]
        plateaus = np.column_stack(
            (PLATEAU_RADIUS_M * np.cos(angles), PLATEAU_RADIUS_M * np.sin(angles), yaw)
        )
        offsets = plateaus[np.arange(ticks) // width]

    offsets[:, :2] = offsets[:, :2] @ rotation(direction).T
    offsets[:, 2] *= chirality
    return offsets


def packet_plan(clip, seed, condition, traffic, domain):
    """Return the common delayed packet queue and evaluation-only clean/fault dictionaries."""
    source, start, stamp, delays = setup(clip, seed, domain)
    offsets = profile(seed, stamp, condition, clip[-1]["time"] - start + 1)
    queue, clean, faulty = [], {}, {}
    zero = np.zeros(3)
    for frame in clip:
        tick = frame["time"]
        for peer, agent in frame["agents"].items():
            if peer == frame["ego"]:
                continue
            pose = np.asarray(agent["pose"], dtype=float)
            delta = offsets[tick - start] if peer == source else zero
            reported = pose.copy()
            reported[[0, 1, 4]] += delta
            packet = traffic.send(
                frame,
                peer,
                reported,
                seed,
                condition,
                delays[tick, peer],
                delta,
                0.0,
                zero,
            )
            queue.append(packet)
            clean[packet.key] = pose
            faulty[packet.key] = peer == source
    return sorted(queue, key=lambda p: (p.arrival_ms, p.key)), clean, faulty


def fault_audit(clip, seed, condition, domain, queue, clean, faulty):
    """Verify nominal offsets against the float32 pose actually delivered by the wire."""
    source, start, stamp, delays = setup(clip, seed, domain)
    size = clip[-1]["time"] - start + 1
    offsets = profile(seed, stamp, condition, size)
    affected = []
    for packet in queue:
        used = packet.source == source
        assert faulty[packet.key] == used
        expected_pose = clean[packet.key].copy()
        if used:
            delta = offsets[packet.sample - start]
            expected_pose[[0, 1, 4]] += delta
            affected.append(delta)
        assert (
            packet.arrival_ms - packet.sample * PERIOD_MS
            == delays[packet.sample, packet.source]
        )
        assert np.array_equal(packet.pose, expected_pose.astype("<f4"))

    audit = dict(
        faulty_source=source,
        first_faulty_capture=start if affected else None,
        faulty_packets=len(affected),
    )
    if not affected:
        return audit
    affected = np.asarray(affected)
    radii = np.linalg.norm(affected[:, :2], axis=1)
    audit.update(
        min_xy_m=float(radii.min()),
        max_xy_m=float(radii.max()),
        min_abs_yaw_deg=float(np.abs(affected[:, 2]).min()),
        max_abs_yaw_deg=float(np.abs(affected[:, 2]).max()),
    )
    assert np.all(radii >= 0.5) and np.all(radii <= 1.5)
    assert audit["min_abs_yaw_deg"] >= 2 and audit["max_abs_yaw_deg"] <= 6
    if condition == NON_RECURRENT:
        width, count = plateau_timing(size)
        levels = offsets[::width]
        left, right = np.triu_indices(count, 1)
        delta = levels[left] - levels[right]
        separation = np.maximum(
            np.linalg.norm(delta[:, :2], axis=1) / (MISREPAIR_M / 2),
            np.abs(delta[:, 2]) / (MISREPAIR_DEG / 2),
        )
        assert np.all(separation > 1.0)
        audit.update(
            plateau_ticks=width,
            plateaus=count,
            min_separation_in_mode_tolerances=float(separation.min())
            if count > 1
            else None,
        )
    return audit


CONDITIONS = dict(
    zip(
        ("Clean", "Mixed", "Ramp", "All", "Entry", "Walk", "AR(1)", "Distinct"),
        ("Clean", PRIMARY, RAMP, ALL_FAULTY, *NEW_CONDITIONS),
        strict=True,
    )
)


def packets(clip, condition="Mixed", seed=84913, *, domain="v2v4real", budget=2000):
    name = CONDITIONS[condition]
    traffic = Traffic(budget)
    if name in NEW_CONDITIONS:
        return packet_plan(clip, seed, name, traffic, domain)
    return _schedule(
        clip, seed, name, traffic, domain, SimpleNamespace(jitter_ms=0, fault_m=0)
    )

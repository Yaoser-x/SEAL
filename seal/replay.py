"""Replay a clip of prepared object lists. Each clip gets a fresh receiver."""

import argparse
import json
from pathlib import Path

import numpy as np

from .faults import CONDITIONS, packets, state_at
from .metrics import assign, average_precision, targets
from .online import fuse, project
from .receiver import Receiver


def example(ticks=48, peers=1, moving=True):
    """Two common vehicles and one vehicle visible only to a peer."""
    roster = [str(i) for i in range(peers + 1)]
    for t in range(ticks):
        world = np.array(
            [
                [7.0, 1.0, -1.0, 1.5, 1.8, 4.5, 0.0, 0.94],
                [18.0, -4.0, -1.0, 1.5, 1.8, 4.5, 0.2, 0.89],
                [23.0 + t * 0.07, 3.0, -1.0, 1.5, 1.8, 4.5, 0.0, 0.86],
            ]
        )
        agents = {}
        for j, k in enumerate(roster):
            pose = [
                j * 6.0 + (0.15 * t if not j or moving else 0.0),
                j * 2.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ]
            local = project(world, pose, inverse=True)
            if j:
                local[:, :2] += [0.04, -0.03]
                local[:, 7] -= 0.05
            agents[k] = dict(pose=pose, boxes=local[: 3 if j else 2].tolist())
        yield dict(
            time=t,
            scene="example_00_00_01",
            roster=roster,
            ego="0",
            agents=agents,
            truth=project(world, agents["0"]["pose"], inverse=True).tolist(),
        )


def replay(clip, condition="Mixed", seed=84913, domain="v2v4real", memory=True):
    rx = Receiver(memory=memory)
    queue, _, _ = packets(clip, condition, seed, domain=domain)
    for frame, pose, ego, history, _, views, _ in state_at(clip, queue):
        tick = frame["time"]
        output, _ = rx(tick, pose, ego, history, views)
        local = fuse(pose, (ego,), 0.15)
        late = fuse(pose, (ego, *(view.boxes for view in views)), 0.15)
        yield frame, {"Ego-Only": local, "Top-K Late": late, "SEAL": output}


def evaluate(clip, **kwargs):
    rows = {}
    n = 0
    single_mixed = (
        kwargs.get("domain", "v2v4real") == "v2v4real"
        and kwargs.get("condition", "Mixed") == "Mixed"
    )
    for index, (frame, outputs) in enumerate(replay(clip, **kwargs)):
        if single_mixed and index >= len(clip) // 40 * 40:
            continue
        if not frame.get("score", True):
            continue
        truth = targets(frame["truth"])
        n += len(truth[0])
        for name, boxes in outputs.items():
            scores, (_, idx) = assign(boxes, truth)
            rows.setdefault(name, []).extend(zip(scores, idx >= 0))
    if not rows:
        raise ValueError(
            "No scored frames. Single-peer Mixed needs a complete 40-tick cycle."
        )
    result = {}
    for name, entries in rows.items():
        hits = np.array([ok for _, ok in sorted(entries, key=lambda e: -e[0])], bool)
        result[name] = dict(
            AP70=100 * average_precision(hits.cumsum(), (~hits).cumsum(), n),
            matched=int(hits.sum()),
            false_positives=int((~hits).sum()),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clip", type=Path, help="JSONL with one prepared frame per line"
    )
    parser.add_argument("--condition", choices=CONDITIONS, default="Mixed")
    parser.add_argument("--seed", type=int, default=84913)
    parser.add_argument(
        "--multi", action="store_true", help="Rotate faults among multiple peers"
    )
    parser.add_argument("--no-memory", action="store_true")
    parser.add_argument(
        "--predictions", type=Path, help="Write detections instead of scoring"
    )
    args = parser.parse_args()
    clip = (
        [json.loads(line) for line in args.clip.read_text(encoding="utf8").splitlines()]
        if args.clip
        else list(example(peers=2 if args.multi else 1))
    )
    opts = dict(
        condition=args.condition,
        seed=args.seed,
        domain="multi" if args.multi else "v2v4real",
        memory=not args.no_memory,
    )
    if args.predictions:
        with args.predictions.open("w", encoding="utf8") as f:
            for frame, outputs in replay(clip, **opts):
                print(
                    json.dumps(
                        dict(time=frame["time"], boxes=outputs["SEAL"].tolist())
                    ),
                    file=f,
                )
    else:
        print(json.dumps(evaluate(clip, **opts), indent=2))


if __name__ == "__main__":
    main()

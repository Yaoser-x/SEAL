import unittest

import numpy as np
from seal import Receiver, weights
from seal.context import observation
from seal.faults import CONDITIONS, packets, state_at
from seal.metrics import assign, targets
from seal.pipeline import Confirmed
from seal.protocol import TUNABLE
from seal.replay import evaluate, example, replay
from seal.training import collect, fit


class ReceiverTests(unittest.TestCase):
    def test_frozen_model(self):
        model = weights()
        self.assertEqual(np.shape(model["coefficients"]), (31, 5))
        self.assertEqual(model["training_rows"], 179023)
        self.assertEqual(len(model["intercepts"]), 5)

    def test_mixed(self):
        result = evaluate(list(example(40)))
        self.assertEqual(result["SEAL"]["matched"], 99)
        self.assertEqual(result["SEAL"]["false_positives"], 10)
        self.assertEqual(result["Ego-Only"]["matched"], 80)

    def test_conditions(self):
        clip = list(example(peers=2))
        for cond in CONDITIONS:
            with self.subTest(condition=cond):
                rows = list(replay(clip, cond, domain="multi"))
                self.assertEqual(len(rows), len(clip))
                for _, outputs in rows:
                    boxes = outputs["SEAL"]
                    self.assertEqual(boxes.shape[1], 8)
                    self.assertTrue(np.isfinite(boxes).all())
                    self.assertTrue(np.all(np.diff(boxes[:, 7]) <= 0))

    def test_single_assignment(self):
        b = next(example())["truth"][0]
        _, (_, matched) = assign([b, b], targets([b]))
        self.assertEqual(matched.tolist(), [0, -1])

    def test_training_interface(self):
        clip = list(example(10))
        q, _, _ = packets(clip, "Clean")
        core = Confirmed(**TUNABLE, modes=True)
        blocks = []
        for f, pose, ego, h, _, views, _ in state_at(clip, q):
            ctx = observation(core, f["time"], pose, ego, h, views)
            blocks.append(collect(ctx, targets(f["truth"]), "synthetic"))
        model = fit(blocks)
        self.assertTrue(np.isfinite(model["coefficients"]).all())
        Receiver(model)

    def test_exclusive(self):
        from seal.metrics import exclusive_mask, exclusive_recall

        mask = exclusive_mask(
            [[0, 5, 0], [0, 0, 8], [1, 6, 0], [0, 4, 0]], [True, True, False]
        )
        self.assertEqual(mask.tolist(), [True, False, False, False])
        frames = [([0.95, 0.9, 0.8], [-1, 0, 2], mask)]
        self.assertEqual(exclusive_recall(frames, 0), 0)
        self.assertEqual(exclusive_recall(frames, 1), 1)
        self.assertIsNone(exclusive_recall([]))

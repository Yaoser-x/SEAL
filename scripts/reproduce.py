"""Rebuild the held-out Mixed comparison and two secondary endpoints."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
B = 10000


def paired_scores(data):
    # Preserve the original ordering of independent units, including units
    # without a complete Mixed cycle, before selecting the condition.
    rng = np.random.default_rng(753121)
    gw = {t: rng.exponential(size=B) for t in sorted(data.group.unique())}
    sw = {t: rng.exponential(size=B) for t in sorted(data.block.unique())}
    seedw = rng.multinomial(3, [1 / 3] * 3, size=B) / 3
    pool = data.loc[
        :, "Ego-Only":"Const-Vel + Age-Drop [Dev Mixed]/common"
    ].columns.tolist()
    assert len(pool) == 25
    cols = ["SEAL"] + pool
    mixed = data[data.condition == "Mixed"]
    assert (
        set(mixed.seed) == {84913, 97231, 108763} and not mixed[cols].isna().any().any()
    )
    scores = {}
    for name, v in mixed.groupby("dataset"):
        weights = np.column_stack([gw[k] for k in sorted(v.group.unique())])
        weights /= weights.sum(axis=1, keepdims=True)
        result = np.zeros((B + 1, len(cols)))
        for j, (_, u) in enumerate(v.groupby("group")):
            assert u.seed.nunique() == 3
            for i, (_, s) in enumerate(u.groupby("seed")):
                x = s[cols].to_numpy()
                result[0] += (
                    np.average(x, axis=0, weights=s.frames) / weights.shape[1] / 3
                )
                if len(s) == 1:
                    avg = x
                else:
                    w = np.column_stack([sw[t] for t in s.block]) * s.frames.to_numpy()
                    avg = (w / w.sum(axis=1, keepdims=True)) @ x
                result[1:] += (weights[:, j] * seedw[:, i])[:, None] * avg
        # Select once per dataset, keeping the same comparison in every draw.
        winner = result[0, 1:].argmax() + 1
        scores[name] = result[:, [0, winner]]
        print(
            f"{name:16} {result[0, 0]:6.2f}  {result[0, winner]:6.2f}  {cols[winner]}"
        )
    return scores


def main():
    print("Dataset             SEAL  Best25  Selected alternative")
    scores = paired_scores(pd.read_csv(ROOT / "results/scores.csv"))
    assert len(scores) == 7
    for title, names, expected in [
        ("All (7)", sorted(scores), [4.13, 2.87, 5.37]),
        ("Simulated (3)", ["OPV2V", "V2X-Sim 2.0", "V2XSet"], [5.84, 3.33, 8.03]),
        (
            "Recorded road (4)",
            ["CooperScene", "V2V4Real", "V2X-Real", "V2X-Seq-SPD"],
            [2.86, 1.69, 4.12],
        ),
        (
            "Unfitted road (3)",
            ["V2V4Real", "V2X-Real", "V2X-Seq-SPD"],
            [1.62, 0.55, 2.82],
        ),
    ]:
        a, b = np.mean([scores[k] for k in names], axis=0).T
        delta = a - b
        lo, hi = np.quantile(delta[1:], [0.025, 0.975])
        np.testing.assert_allclose([delta[0], lo, hi], expected, rtol=0, atol=0.005)
        print(
            f"{title:18} {a[0]:6.2f}  {b[0]:6.2f}  +{delta[0]:.2f} pp [{lo:.2f}, {hi:.2f}]"
        )
    x = pd.read_csv(ROOT / "results/core_effects.csv")
    x = x[
        (x.scope == "all-7") & (x.condition == "Single-Faulty-Peer + Delay")
    ].set_index("arm")
    net = x.added_TP - x.ego_TP_lost
    fp = x.cooperative_FP_delta
    changes = [100 * (net.m14 / net.rule_heads - 1), 100 * (fp.m14 / fp.rule_heads - 1)]
    np.testing.assert_allclose(changes, [11.3, -49.3], rtol=0, atol=0.05)
    print(
        f"Net gains {changes[0]:+.1f}%, additional false positives {changes[1]:+.1f}% vs analytic scores"
    )
    c = pd.read_csv(ROOT / "figures/curves.csv")
    r = c[(c.scope == "All-7") & (c.budget == 1)].set_index("arm").value
    seal = r.pop("SEAL/common")
    assert len(r) == 5
    np.testing.assert_allclose([seal, r.max()], [12.55, 5.72], rtol=0, atol=0.005)
    print(
        f"Exclusive-view recall at 1 FP/frame: {seal:.2f}% vs {r.max():.2f}% ({r.idxmax()})"
    )


if __name__ == "__main__":
    main()

"""Independent pose and age sweeps, averaged equally over datasets."""

from figure_style import *
from domains import domains
import pandas as pd
import numpy as np


def scan():
    raw = pd.read_csv(FIGURES / "data/sweeps.csv")
    assert len(raw) == 6048 and set(raw.domain) == set(domains)
    assert set(raw.seed) == {84913, 97231, 108763}
    wide = raw.pivot(
        index=["domain", "group", "scene", "frames"],
        columns=["condition", "intensity", "seed", "method"],
        values="AP70",
    ).sort_index(axis=1)
    info = wide.index.to_frame(index=False)
    assert len(info) == 14 and info.frames.sum() == 1917 and not wide.isna().any().any()
    rng = np.random.default_rng(75014)

    def weights(n, random):
        s = rng.exponential(size=(n, len(info))) if random else np.ones((n, len(info)))
        s *= info.frames.to_numpy()
        for ids in info.groupby("group").indices.values():
            s[:, ids] /= s[:, ids].sum(1, keepdims=True)
            if random:
                s[:, ids] *= rng.exponential(size=(n, 1))
        for ids in info.groupby("domain").indices.values():
            s[:, ids] /= s[:, ids].sum(1, keepdims=True)
        return s / 7

    base = wide.T.dot(weights(1, False)[0])
    t = base.groupby(level=["condition", "intensity", "method"]).mean().unstack()
    full = wide.xs("M14", axis=1, level="method")
    arr = (weights(10000, True) @ full.to_numpy()).reshape(10000, -1, 3)
    draws = np.take_along_axis(arr, rng.integers(0, 3, (10000, 1, 3)), axis=2).mean(2)
    bands = np.quantile(draws, [0.025, 0.975], axis=0)
    assert np.allclose(t.loc[("translation", 0.4), "M14"], 45.23, atol=0.005)
    assert np.allclose(t.xs(0, level=1), t.iloc[0])
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.69))
    fig.subplots_adjust(left=0.072, right=0.98, bottom=0.25, top=0.86, wspace=0.37)
    specs = [
        ("M14", "SEAL"),
        ("Ego-Only", "Ego-Only"),
        ("Const-Vel + Age-Drop [Dev Mixed]", "CV+age (M)"),
        ("Source Isolation Mixed", "SI (M)"),
        ("CoAlign + motion/fallback [Dev Mixed]", "CoAlign+m/f (M)"),
        ("CoAlign", "CoAlign"),
    ]
    for i, (a, k, label, title) in enumerate(
        zip(
            axs,
            ["translation", "yaw", "delay"],
            ["Per-axis standard deviation (m)", "Standard deviation (°)", "Delay (ms)"],
            ["Translation error", "Yaw error", "Delivery delay"],
        )
    ):
        axes_setup(a)
        q = t.loc[k]
        band(a, q.index, *bands[:, t.index.get_level_values(0) == k])
        for col, name in specs:
            assert q[col].between(10, 70).all()
            curve(a, q.index, q[col], name)
        a.set_xticks(
            [np.linspace(0, 1, 6), np.linspace(0, 2, 5), np.arange(5) * 100][i]
        )
        a.set_yticks(range(10, 71, 10))
        a.set_ylim(10, 70)
        a.set_ylabel(AP)
        a.set_xlabel(label)
        panel(fig, a, "abc"[i], title)
    assert bands.min() >= 10 and bands.max() <= 70
    method_key(fig, axs[0])
    export(fig, "scan")


if __name__ == "__main__":
    scan()

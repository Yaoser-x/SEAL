"""Registration-error tails and refitted registration-feature effects."""

from figure_style import *
from domains import conds, domains
import pandas as pd
import numpy as np


def spatial():
    b = pd.read_csv(FIGURES / "data/geometry_bins.csv")
    t = pd.read_csv(FIGURES / "data/geometry_tail.csv")
    d = pd.read_csv(FIGURES / "data/convergence.csv")
    d = (
        d[(d.condition == conds[1]) & (d.metric == "vs_no_diagnostics")]
        .set_index("scope")
        .loc[domains]
    )
    assert b.targets.sum() == 24802 and len(d) == 7
    fig, (a, h) = plt.subplots(1, 2, figsize=(7.16, 2.82))
    fig.subplots_adjust(left=0.08, right=0.975, top=0.798, bottom=0.24, wspace=0.56)
    axes_setup(a)
    axes_setup(h, categorical=True)
    a.set(xlim=(0, 1.5), ylim=(0, 100), xticks=np.arange(6) * 0.3)
    for k, (x, c, l) in enumerate(
        zip(b.x_median, (NAVY, TEAL, OCHRE, SEAL), (":", "-.", "--", "-"))
    ):
        a.plot(
            t.threshold_m,
            t[f"q{k + 1}"],
            lw=1.45,
            color=c,
            ls=l,
            label=f"Q{k + 1} ({x:.3f} m)",
        )
    a.set_xlabel("Registration error threshold (m)")
    a.set_ylabel("Boxes above threshold (%)")
    lines = a.get_lines()
    key(
        fig,
        [lines[i] for i in [0, 2, 1, 3]],
        columns=2,
        x=a.get_position().x0 + a.get_position().width / 2,
    )
    domain_key(fig, x=h.get_position().x0 + h.get_position().width / 2, top=10)
    panel(fig, a, "a", "Error by geometric scale")
    for i, v in enumerate(d.itertuples()):
        interval(h, i, v.pp, v.lo, v.hi, i >= 4)
    h.set_yticks(range(7), domains)
    h.set_ylim(6.5, -0.5)
    h.set_ylabel("Dataset")
    h.set_xlabel(GAIN)
    panel(fig, h, "b", "Effect of registration features")
    export(fig, "spatial")


if __name__ == "__main__":
    spatial()

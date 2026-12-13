import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
from matplotlib.transforms import Affine2D

FIGURES = Path(__file__).resolve().parent
SINGLE_COLUMN = 3.48
DOUBLE_COLUMN = 7.16
SEAL = "#C7452B"
NAVY = "#1F4E79"
TEAL = "#007D73"
SLATE = "#5C768D"
OCHRE = "#AF7219"
INK = "#23364B"
FRAME = "#AAB5BE"
GRID = "#E2E8ED"
PALE = "#F4F6F8"

plt.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "font.size": 8.5,
        "mathtext.fontset": "stix",
        "axes.labelsize": 9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": FRAME,
        "axes.linewidth": 0.6,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "grid.color": GRID,
        "grid.linewidth": 0.45,
        "legend.fontsize": 8.5,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def export(fig, name):
    output = FIGURES / "out"
    output.mkdir(exist_ok=True)
    for suffix in ("pdf",):
        fig.savefig(output / f"{name}.{suffix}", dpi=600, facecolor="white")
    if name == "fig4_domains":
        fig.savefig(output / "domains.png", dpi=225, facecolor="white")
    plt.close(fig)


from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Each receiver keeps its color and shape. In the paired sweeps the line
# pattern is reserved for the domain or the packet condition.
AP = r"BEV AP$_{70}$ (%)"
GAIN = r"Change in BEV AP$_{70}$ (percentage points)"
METHODS = {
    "SEAL": (SEAL, "o", "-"),
    "Ego-Only": (INK, "x", "--"),
    "CV+age (M)": (NAVY, "s", "-"),
    "SI (M)": (TEAL, "^", "-."),
    "CoAlign+m/f (M)": ("#715597", "D", ":"),
    "CoAlign": (OCHRE, "v", "--"),
    "HERO-style": (OCHRE, "P", "--"),
    "Top-K Late": (SLATE, "v", "--"),
}


def curve(ax, x, y, name, pattern=None):
    color, mark, style = METHODS[name]
    main = name == "SEAL"
    return ax.plot(
        x,
        y,
        color=color,
        linestyle=pattern or style,
        marker=mark,
        markerfacecolor=color if main or mark == "x" else "white",
        markeredgewidth=0.9,
        markersize=3.8 if main else 3.45,
        linewidth=1.55 if main else 1.1,
        label=name,
        zorder=12 - list(METHODS).index(name),
    )[0]


def band(ax, x, lower, upper):
    ax.fill_between(x, lower, upper, color=SEAL, alpha=0.14, linewidth=0, zorder=1)


def key(fig, handles, labels=None, *, x=0.5, top=3, columns=None, spacing=1.4):
    return fig.legend(
        handles,
        labels or [h.get_label() for h in handles],
        loc="upper center",
        bbox_to_anchor=(x, 1 - top / (72 * fig.get_figheight())),
        frameon=False,
        ncol=columns or len(handles),
        borderaxespad=0,
        borderpad=0.2,
        columnspacing=spacing,
        labelspacing=0.45,
        handletextpad=0.45,
        handlelength=2.15,
    )


def method_key(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    handles[0] = (Patch(facecolor=SEAL, alpha=0.14, edgecolor="none"), handles[0])
    labels[0] = "SEAL (95% interval)"
    key(fig, handles, labels, spacing=1.2)


def panel(fig, ax, letter, title):
    pos = ax.get_position()
    fig.text(
        (pos.x0 + pos.x1) / 2,
        9 / (72 * fig.get_figheight()),
        f"({letter})  {title}",
        ha="center",
        va="center",
        fontsize=9.2,
    )


def axes_setup(ax, categorical=False):
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x" if categorical else "y")
    ax.tick_params(pad=2.5)
    ax.xaxis.labelpad = 2
    ax.yaxis.labelpad = 3
    if categorical:
        ax.axvline(0, color=INK, lw=0.85, ls="--", zorder=1)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)


def interval(ax, i, mean, lo, hi, road):
    ax.errorbar(
        mean,
        i,
        xerr=[[mean - lo], [hi - mean]],
        fmt="s" if road else "o",
        color=TEAL if road else NAVY,
        ms=4,
        capsize=2,
        lw=1.2,
    )


def domain_key(fig, **kwargs):
    handles = [
        Line2D([], [], color=c, ls="", marker=m, ms=4.3, label=l)
        for c, m, l in [(NAVY, "o", "Simulation"), (TEAL, "s", "Road recordings")]
    ]
    key(fig, handles, **kwargs)

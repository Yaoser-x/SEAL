from figure_style import *

M14, SI, EGO, TOP = "M14", "Source Isolation Mixed", "Ego-Only", "Top-K Late"
SHORT = {M14: "SEAL", SI: "SI (M)", EGO: "Ego-Only", TOP: "Top-K Late"}


def figures(scopes):
    data = {
        (d["experiment"], d["condition"], d["case"], d["scope"], d["arm"]): d["AP70"]
        for d in scopes
    }
    orig_noise = {
        (d["scope"], d["id"]): d for d in read_csv(FIGURES / "data/noise.csv")
    }
    orig_budget = {
        (d["condition"], d["cap_B_per_100ms"], d["arm"]): d
        for d in read_csv(FIGURES / "data/budget.csv")
    }
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 3.05))
    fig.subplots_adjust(left=0.077, right=0.982, bottom=0.255, top=0.815, wspace=0.235)
    bias_ids = ["clean", *(f"bias{i}" for i in range(1, 7))]
    for scope, pattern in (("sim", "-"), ("road", "--")):
        for arm in (M14, SI, EGO):
            values = [data["fig6_bias", "Clean", case, scope, arm] for case in bias_ids]
            for case, value in zip(bias_ids, values, strict=True):
                old = orig_noise[scope, case]
                if arm == M14:
                    assert abs(value - float(old["AP70"])) < 1e-8
                elif arm == EGO:
                    assert abs(value - (float(old["AP70"]) - float(old["ego"]))) < 1e-8
            curve(a, range(len(bias_ids)), values, SHORT[arm], pattern)
    for condition, pattern in (("Clean", "-"), ("Single-Faulty-Peer + Delay", "--")):
        for arm in (M14, SI, TOP):
            values = [
                data["budget", condition, str(cap), "all", arm]
                for cap in [500, 1000, 1500, 2000]
            ]
            if arm != SI:
                assert all(
                    abs(
                        value
                        - float(orig_budget[condition, str(cap), arm]["mean_AP70"])
                    )
                    < 1e-8
                    for cap, value in zip([500, 1000, 1500, 2000], values, strict=True)
                )
            curve(b, [500, 1000, 1500, 2000], values, SHORT[arm], pattern)
    for ax, letter, title, groups in [
        (a, "a", "Fixed peer pose bias", ["Simulation", "Road recordings"]),
        (b, "b", "Message budget", ["Clean", "Mixed"]),
    ]:
        axes_setup(ax)
        ax.set_ylim(30, 80)
        ax.set_yticks(range(30, 81, 10))
        ax.set_ylabel(AP)
        panel(fig, ax, letter, title)
        x = ax.get_position().x0 + ax.get_position().width / 2
        lines = ax.get_lines()[:3]
        markers = [
            Line2D(
                [],
                [],
                marker=h.get_marker(),
                ls="",
                color=h.get_color(),
                mfc=h.get_markerfacecolor(),
                ms=4,
                label=h.get_label(),
            )
            for h in lines
        ]
        key(fig, markers, x=x, spacing=1.0)
        key(
            fig,
            [
                Line2D([], [], color=INK, ls=l, lw=1.25, label=g)
                for l, g in zip(["-", "--"], groups)
            ],
            top=18,
            x=x,
        )
    a.set_xticks(
        range(7),
        [
            f"{float(orig_noise['sim', key]['m']):g}\n{float(orig_noise['sim', key]['deg']):g}°"
            for key in bias_ids
        ],
    )
    a.set_xlabel("Translation (m) and yaw (°)")
    b.set_xticks([500, 1000, 1500, 2000])
    b.set_xlabel("Message budget (B per 100 ms)")
    fig.align_xlabels([a, b])
    for axis in (a, b):
        assert all(
            30 < min(l.get_ydata()) and max(l.get_ydata()) < 80 for l in axis.lines
        )
    export(fig, "fig6_scales")


if __name__ == "__main__":
    rows = read_csv(FIGURES / "data/sensitivity.csv")
    for x in rows:
        x["AP70"] = float(x["AP70"])
    figures(rows)

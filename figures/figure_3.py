"""Plot cumulative mortality and risk differences for days 1 through 90."""


def main():
    from common import paths

    FONTS, OUT, INPUT = paths(__doc__, requires_input=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import font_manager as fm

    for name in ["Times New Roman", "Times New Roman Bold"]:
        fm.fontManager.addfont(str(FONTS / (name + ".ttf")))
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.linewidth": 0.9,
            "font.size": 10.5,
            "xtick.major.size": 4,
            "ytick.major.size": 4,
            "legend.fontsize": 10,
            "legend.frameon": False,
        }
    )
    v = np.loadtxt(INPUT)
    if (
        v.shape != (90, 3)
        or not np.isfinite(v).all()
        or not np.array_equal(v[:, 0], np.arange(1, 91))
        or (np.diff(v[:, 1:], axis=0) < 0).any()
        or (v[:, 1:] < 0).any()
        or (v[:, 1:] > 1).any()
    ):
        raise ValueError(
            "Supply ordered days 1 through 90 and two nondecreasing cumulative risks in [0, 1]."
        )
    x, c, d = np.vstack(([0, 0, 0], v)).T
    c *= 100
    d *= 100
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.6))
    fig.subplots_adjust(left=0.078, bottom=0.155, right=0.98, top=0.949, wspace=0.315)
    red = "#B50000"
    for ax in [a, b]:
        ax.set_xticks(np.arange(0, 91, 15))
        ax.set_xlim(0, 92)
        ax.set_xlabel("Days after AKI onset", labelpad=6)
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(pad=4)
    if max(c.max(), d.max()) <= 12:
        a.set_ylim(0, 12)
        a.set_yticks([0, 3, 6, 9, 12])
    else:
        a.set_ylim(0, 1.10 * max(c.max(), d.max()))
    a.set_ylabel("Adjusted cumulative\nall-cause mortality, %", labelpad=6)
    a.step(
        x,
        d,
        where="post",
        c="k",
        linestyle=(0, (4, 2.4)),
        lw=1.5,
        label="Discontinuation",
    )
    a.step(x, c, where="post", c=red, lw=1.5, label="Continuation")
    a.legend(loc="upper left", borderaxespad=0.3, handlelength=2.75, handletextpad=0.65)
    if (c - d).min() >= -4 and (c - d).max() <= 1:
        b.set_ylim(-4, 1)
        b.set_yticks(range(-4, 2))
    b.set_ylabel("Risk difference, percentage points", labelpad=6)
    b.axhline(0, ls=(0, (1.8, 3)), lw=0.8, c="k")
    b.step(
        x, c - d, where="post", c=red, lw=1.5, label="Continuation − discontinuation"
    )
    b.legend(loc="upper right", borderaxespad=0.3)
    for ax, y, col in [(a, c, red), (a, d, "k"), (b, c - d, red)]:
        ax.plot(
            [30, 90],
            y[[30, 90]],
            linestyle="none",
            marker="o",
            color=col,
            ms=4.2,
            mec="white",
            mew=0.65,
            zorder=3,
            clip_on=False,
        )
    for fmt in ["png", "pdf"]:
        fig.savefig(
            OUT / ("Figure_3_All_cause_mortality." + fmt), dpi=500, facecolor="white"
        )


if __name__ == "__main__":
    main()

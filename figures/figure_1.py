"""Study timeline, shown schematically with categorical time markers."""


def main():
    from common import paths

    FONTS, OUT = paths(__doc__)

    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for name in (
        "Times New Roman.ttf",
        "Times New Roman Bold.ttf",
        "Times New Roman Italic.ttf",
    ):
        font_manager.fontManager.addfont(str(FONTS / name))
    mpl.rcParams.update(
        {
            "font.family": "Times New Roman",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
        }
    )
    K = "#181818"

    def chart(h):
        fig = plt.figure(figsize=(7.35, h), facecolor="white")
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 100), ylim=(0, 100))
        ax.axis("off")
        return fig, ax

    def label(
        ax, x, y, s, size=9, weight="normal", color=K, ha="left", va="center", **kw
    ):
        return ax.text(
            x,
            y,
            s,
            ha=ha,
            va=va,
            fontsize=size,
            fontweight=weight,
            color=color,
            linespacing=1.16,
            **kw,
        )

    def line(ax, x0, y0, x1, y1, col=K, lw=0.85, **kw):
        return ax.plot(
            [x0, x1], [y0, y1], color=col, lw=lw, solid_capstyle="round", **kw
        )

    def export(fig, stem):
        fig.savefig(OUT / f"{stem}.pdf", bbox_inches=None)
        fig.savefig(OUT / f"{stem}.png", dpi=600, bbox_inches=None, facecolor="white")
        plt.close(fig)

    def timeline():
        fig, ax = chart(3.48)
        # The three periods use schematic spacing. The day-1 line links cloning,
        # the two strategy bars and the single common follow-up clock.
        xs = [3.0, 20.3, 37.5, 52.0, 67.5, 83.5, 96.4]
        axis_y = 79.0
        line(ax, xs[0], axis_y, xs[-1], axis_y, col="#313131", lw=1.15)
        ticks = [
            ("30 days", "before admission"),
            ("Admission", ""),
            ("Day 0", "AKI onset"),
            ("Day 1", "Time zero"),
            ("Day 2", ""),
            ("Day 30", ""),
            ("Day 90", ""),
        ]
        for i, (x, (t, note)) in enumerate(zip(xs, ticks)):
            anchor = "left" if i == 0 else ("right" if i == 6 else "center")
            label(ax, x, 94.0, t, size=9.6, ha=anchor, weight="bold")
            if note:
                label(ax, x, 87.1, note, size=8.7, ha=anchor)
            ax.plot(
                x,
                axis_y,
                marker="o",
                markersize=6 if i == 3 else 3.5,
                color=K,
                markerfacecolor=K if i == 3 else "white",
                markeredgewidth=0.9,
                zorder=5,
            )

        def bracket(x1, x2, y):
            line(ax, x1, y, x2, y, col="#4a4a4a", lw=0.95)
            for x in (x1, x2):
                line(ax, x, y, x, y + 2.0, col="#4a4a4a", lw=0.95)

        bracket(3.0, 19.7, 73.0)
        bracket(20.9, 36.6, 73.0)
        label(ax, 11.2, 63.0, "RASi coverage", ha="center", size=8.9)
        label(ax, 11.2, 56.6, "≥1 day", ha="center", size=8.7)
        label(ax, 28.7, 63.0, "Inpatient RASi", ha="center", size=8.9)
        label(ax, 28.7, 56.6, "administration", ha="center", size=8.7)
        # Explicit alternative pre-AKI routes.
        line(ax, 11.3, 50.0, 28.7, 50.0, col="#686868", lw=0.68)
        for x in (11.3, 28.7):
            line(ax, x, 50.0, x, 52.0, col="#686868", lw=0.68)
        label(ax, 20, 43.9, "Either route qualifies", ha="center", size=8.5)
        # Aligned decision opportunities. The labels run next to the spans they explain.
        line(ax, 52.0, 78.4, 52.0, 18.5, col="#777777", lw=0.8)
        for y, word, detail in (
            (
                62.3,
                "Continuation",
                "Dose on day 1, or on day 2 if\nstill hospitalized and untreated.",
            ),
            (
                38.9,
                "Discontinuation",
                "Withhold RASi on days 1 and 2\nwhile hospitalized.",
            ),
        ):
            line(ax, 52, y, 67.5, y, col=K, lw=1.55)
            ax.plot(52, y, marker="o", markersize=3.5, color=K)
            line(ax, 67.5, y - 1.5, 67.5, y + 1.5, col=K, lw=1.15)
            label(ax, 59.8, y + 5.3, word, ha="center", size=9.5, weight="bold")
            label(ax, 70.1, y - 1.3, detail, ha="left", size=8.55)
        label(ax, 49.1, 26.8, "One clone per strategy", ha="right", size=8.5)
        line(ax, 49.8, 26.8, 51.9, 26.8, col="#5d5d5d", lw=0.7)
        follow = 17.5
        line(ax, 52, follow, 96.4, follow, col=K, lw=1.1)
        for i in (5, 6):
            x = xs[i]
            ax.plot(
                [x],
                [follow],
                marker="D",
                markersize=4.5,
                markerfacecolor="white",
                markeredgecolor=K,
                markeredgewidth=1,
            )
        label(
            ax, 49.1, follow, "Outcome follow-up", ha="right", size=9.2, weight="bold"
        )
        label(ax, 52, 9.8, "From day 1", size=8.7)
        label(ax, 91, 9.8, "Risk estimates", ha="center", size=8.7)
        export(fig, "Figure_1_Study_timeline")

    timeline()


if __name__ == "__main__":
    main()

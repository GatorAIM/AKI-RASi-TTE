"""Draw the clinical diagram for the two-decision AKI/RASi analysis."""


def main():
    from common import paths

    FONTS, OUT = paths(__doc__)

    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, patheffects
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    from matplotlib.path import Path as Curve

    font_dir = FONTS
    for face in ("Times New Roman.ttf", "Times New Roman Bold.ttf"):
        font_manager.fontManager.addfont(str(font_dir / face))
    mpl.rcParams.update({"font.family": "Times New Roman", "axes.unicode_minus": False})
    W, H = 8.44 * 72, 5.8 * 72
    fig = plt.figure(figsize=(8.44, 5.8), dpi=150, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    ax.axis("off")
    black = "#101010"

    def label(x, y, text, fs=10.5, bold=True, alignment="center", color=black):
        return ax.text(
            x,
            y,
            text,
            va="center",
            ha=alignment,
            linespacing=1.16,
            fontsize=fs,
            color=color,
            weight="bold" if bold else "normal",
            zorder=10,
        )

    def box(x, y, w, h, txt, kind="base", fs=10.8, desc=None):
        radius = 9 if kind == "outcome" else 1.6
        fill = {"drug": "#ededed", "outcome": "#dfdfdf", "window": "#f7f7f7"}.get(
            kind, "white"
        )
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={radius}",
                facecolor=fill,
                edgecolor="#171717",
                lw=1.35 if kind == "drug" else 0.91,
                linestyle=(0, (4, 2.3)) if kind == "latent" else "solid",
                zorder=9,
            )
        )
        if desc is None:
            label(x + w / 2, y + h / 2, txt, fs)
        else:
            label(x + w / 2, y + 13.5, txt, fs)
            label(x + w / 2, y + 37, desc, 9.65, False)

    def arrow(*v, kind="history", over=False):
        color, lw, dash = {
            "history": ("#3e3e3e", 0.95, "-"),
            "drug": ("#101010", 1.44, "-"),
            "latent": ("#424242", 1.0, (0, (4.2, 2.65))),
            "capture": ("#282828", 1.05, (0, (1, 2.35))),
        }[kind]
        if len(v) == 2:
            path = Curve(v, [Curve.MOVETO, Curve.LINETO])
        else:
            assert (len(v) - 1) % 3 == 0
            path = Curve(v, [Curve.MOVETO] + [Curve.CURVE4] * (len(v) - 1))
        arr = FancyArrowPatch(
            path=path,
            arrowstyle="-|>,head_length=4.2,head_width=2.05",
            mutation_scale=1,
            linewidth=lw,
            color=color,
            linestyle=dash,
            joinstyle="round",
            capstyle="round",
            zorder=3 if over else 2,
        )
        if over:
            arr.set_path_effects(
                [
                    patheffects.Stroke(linewidth=lw + 3.2, foreground="white"),
                    patheffects.Normal(),
                ]
            )
        ax.add_patch(arr)
        # Use solid heads on dashed and dotted paths as well.
        if kind in ("latent", "capture"):
            x, y = v[-1]
            a, b = v[-2]
            d = ((x - a) ** 2 + (y - b) ** 2) ** 0.5
            u, w = (x - a) / d, (y - b) / d
            ax.fill(
                [x, x - 5.1 * u + 2.5 * w, x - 5.1 * u - 2.5 * w],
                [y, y - 5.1 * w - 2.5 * u, y - 5.1 * w + 2.5 * u],
                fc=color,
                edgecolor="none",
                zorder=4,
            )

    # Times are staggered for legibility. These are assumptions about possible
    # pathways, not fitted coefficients or a claim of a sufficient adjustment set.
    # Through day 0 to day-1 treatment, updated history, day-2 treatment, death, observation.
    arrow((119, 101), (135, 122), (149, 139), (154, 171))
    arrow((198, 73), (244, 73))
    arrow((175, 101), (223, 130), (327, 113), (378, 171))
    arrow((166, 45), (218, 2), (351, 6), (423, 18), (510, 32), (555, 102), (558, 171))
    arrow(
        (23, 77),
        (4, 105),
        (5, 209),
        (6, 289),
        (6, 360),
        (156, 370),
        (248, 348),
        kind="capture",
    )
    # Day 1 treatment to day 1 clinical history and both treatment nodes to mortality.
    arrow((194, 171), (211, 141), (240, 126), (272, 101), kind="drug", over=True)
    arrow((393, 101), (409, 121), (418, 139), (421, 171))
    arrow((466, 73), (501, 78), (519, 121), (531, 171))
    arrow((225, 193), (353, 193), kind="drug")
    arrow((465, 193), (504, 193), kind="drug")
    # Possible residual common causes of decisions, mortality and ascertainment.
    arrow((98, 259), (110, 238), (129, 230), (144, 215), kind="latent")
    arrow((183, 274), (255, 270), (349, 276), (394, 215), kind="latent")
    arrow((183, 290), (282, 312), (440, 319), (533, 215), kind="latent")
    arrow((158, 304), (193, 319), (224, 332), (248, 332), kind="latent")
    arrow((206, 215), (280, 256), (440, 258), (518, 215), kind="drug", over=True)
    # Both occurrence and observation of a death are needed for a recorded event.
    arrow((368, 340), (468, 340), kind="capture")
    arrow((573, 215), (604, 258), (598, 296), (562, 318), kind="capture")
    box(
        23,
        45,
        175,
        56,
        "Baseline history through day 0",
        fs=10.65,
        desc="Patient and site characteristics,\nclinical status and medication use",
    )
    box(
        244,
        45,
        222,
        56,
        "Day 1 clinical history",
        fs=10.65,
        desc="Mean SBP, peak SCr, peak potassium,\nIV vasopressors and non-RASi oral drugs",
    )
    box(113, 171, 112, 44, "Day 1 RASi\ndecision", "drug")
    box(353, 171, 112, 44, "Day 2 RASi\ndecision", "drug")
    box(504, 171, 94, 44, "Death", "outcome")
    box(
        29,
        259,
        154,
        45,
        "Unmeasured illness severity\nand care preferences",
        "latent",
        10,
    )
    box(248, 318, 120, 44, "EHR observation\nwindow", "window")
    box(468, 318, 125, 44, "All-cause mortality", "outcome")
    for x, kind, text in [
        (8, "history", "Measured history"),
        (154, "drug", "Treatment pathway"),
        (315, "latent", "Unmeasured cause"),
        (481, "capture", "Ascertainment"),
    ]:
        arrow((x, 397), (x + 22, 397), kind=kind)
        label(x + 27, 397, text, 9.15, False, "left")
    fig.savefig(
        OUT / "eFigure_1_Directed_acyclic_graph.png", dpi=450, facecolor="white"
    )
    mpl.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none"})
    fig.savefig(OUT / "eFigure_1_Directed_acyclic_graph.pdf", facecolor="white")


if __name__ == "__main__":
    main()

"""Plot day-3 absolute standardized differences before and after weighting."""


def main():
    from common import paths

    FONTS, OUT, INPUT = paths(__doc__, requires_input=True)

    from math import isfinite

    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_dir = FONTS
    for face in ("Times New Roman.ttf", "Times New Roman Bold.ttf"):
        font_manager.fontManager.addfont(str(font_dir / face))
    mpl.rcParams.update(
        {
            "font.family": "Times New Roman",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
        }
    )
    keys = [
        ["age", "sex", "recorded_race", "baseline_bmi_kg_m2", "site", "year"],
        ["egfr", "stage", "days_before_aki"],
        ["sbp0", "sbp_min_d0", "scr0", "k0", "d0_sodium", "d0_hemoglobin_g_dl"],
        ["ht", "dm", "hf", "ascvd", "cci_no_age", "cci_unassessable", "dx_opportunity"],
        ["poa_sepsis", "poa_dnr", "poa_palliative"],
        [
            "eligibility_group",
            "days_since_rasi_evidence",
            "med0_acei",
            "med0_arb",
            "med0_arni",
            "med0_unknown",
        ],
        [
            "d0_statin",
            "d0_beta_blocker",
            "d0_ccb",
            "d0_loop_diuretic",
            "d0_ppi",
            "d0_glucose_lowering",
            "d0_nsaid",
        ],
        ["sbp1", "scr1", "k1", "iv_pressor_d1", "other_oral_med_d1"],
    ]
    groups = [
        (
            "Patient and admission characteristics",
            [
                "Age",
                "Recorded sex",
                "Recorded race",
                "Body mass index",
                "Health care site",
                "Admission year",
            ],
        ),
        (
            "Kidney function and timing of AKI",
            ["Baseline eGFR", "AKI stage at onset", "Days from admission to AKI"],
        ),
        (
            "Day 0 blood pressure and laboratory values",
            [
                "Mean systolic blood pressure",
                "Minimum systolic blood pressure",
                "Maximum serum creatinine",
                "Maximum serum or plasma potassium",
                "Median serum sodium",
                "Median hemoglobin",
            ],
        ),
        (
            "Comorbidities and diagnostic records",
            [
                "Hypertension",
                "Diabetes mellitus",
                "Heart failure",
                "Atherosclerotic cardiovascular disease",
                "Age-free Charlson score",
                "Charlson score unavailable",
                "Prior-year diagnosis records available",
            ],
        ),
        (
            "Conditions and care goals at admission",
            ["Sepsis", "Do-not-resuscitate status", "Palliative care"],
        ),
        (
            "RASi exposure through day 0",
            [
                "Source of pre-AKI RASi evidence",
                "Days since last pre-AKI RASi record",
                "ACE inhibitor on day 0",
                "ARB on day 0",
                "ARNI on day 0",
                "Uncertain day 0 RASi history",
            ],
        ),
        (
            "Other medications on day 0",
            [
                "Statin",
                "β-Blocker",
                "Calcium channel blocker",
                "Loop diuretic",
                "Proton pump inhibitor",
                "Glucose-lowering agent",
                "NSAID",
            ],
        ),
        (
            "Day 1 history for the day 2 decision",
            [
                "Mean systolic blood pressure",
                "Maximum serum creatinine",
                "Maximum serum or plasma potassium",
                "Intravenous vasopressor",
                "Oral medication other than a RASi",
            ],
        ),
    ]
    rows = [
        line.split()
        for line in INPUT.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    values = {key: (float(a), float(b)) for key, a, b in rows}
    expected = [key for group in keys for key in group] + ["scr_change"]
    if len(values) != len(rows) or set(values) != set(expected):
        raise ValueError("Provide each covariate key and scr_change exactly once.")
    if not all(isfinite(x) and 0 <= x <= 0.8 for pair in values.values() for x in pair):
        raise ValueError(
            "Absolute standardized differences must fit the 0 to 0.8 plotting scale."
        )
    plotted = []
    for items, (hdr, labels) in zip(keys, groups, strict=True):
        plotted.append(
            (
                hdr,
                [
                    (label, *values[key])
                    for key, label in zip(items, labels, strict=True)
                ],
            )
        )
    plotted.append(
        (
            "Additional diagnostic",
            [("Peak creatinine, day 1 minus day 0", *values["scr_change"])],
        )
    )
    W, H = 738, 439.2
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=156, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    ax.axis("off")
    black = "#111111"

    def label(x, y, text, fs=8.1, bold=False, alignment="left", color=black):
        return ax.text(
            x,
            y,
            text,
            va="center",
            ha=alignment,
            fontsize=fs,
            color=color,
            weight="bold" if bold else "normal",
            zorder=10,
        )

    def before(x, y):
        ax.plot(
            x,
            y,
            linestyle="",
            marker="o",
            ms=4.5,
            mew=0.86,
            mfc="white",
            mec=black,
            zorder=5,
        )

    def after(x, y):
        ax.plot(
            x,
            y,
            linestyle="",
            marker="D",
            ms=3.48,
            mew=0.38,
            mfc=black,
            mec=black,
            zorder=6,
        )

    def line(x1, x2, y1, y2, ls="-", lw=0.54, c="#cbcbcb"):
        ax.plot([x1, x2], [y1, y2], color=c, lw=lw, linestyle=ls, solid_capstyle="butt")

    def ref(x1, x2, y1, y2):
        line(x1, x2, y1, y2, (0, (3, 2.2)), 0.77, "#676767")

    before(194, 8.6)
    label(202, 8.6, "Before weighting", 8.9)
    after(319, 8.6)
    label(327, 8.6, "After weighting", 8.9)
    ref(426, 448, 8.6, 8.6)
    label(453, 8.6, "Reference at 0.10", 8.9)
    line(3, W - 3, 19, 19, c="#121212", lw=0.75)
    line(W / 2, W / 2, 22, H - 4, c="#d0d0d0", lw=0.6)
    texts = []

    def panel(left, items):
        center = left + 216
        start = left + 153
        end = left + 279
        num1 = left + 306
        num2 = left + 340

        def at(x):
            return start + (end - start) * x / 0.8

        label(left, 31.5, "Characteristic", 8.4, True)
        label(center, 27.0, "Absolute SMD", 8.4, True, "center")
        label(num1, 31.5, "Before", 8.4, True, "center")
        label(num2, 31.5, "After", 8.4, True, "center")
        for tick in (0, 0.2, 0.4, 0.6, 0.8):
            label(
                at(tick),
                37.25,
                "0" if tick == 0 else f"{tick:.1f}",
                7.45,
                False,
                "center",
            )
        line(left, left + 355, 44, 44, c="#333333", lw=0.7)
        t = 45
        row_h = 14.15
        head_h = (H - t - 3 - row_h * 22) / len(items)
        for title, group in items:
            label(left, t + head_h * 0.52, title, 8.44, True)
            t += head_h
            for tick in (0, 0.2, 0.4, 0.6, 0.8):
                line(
                    at(tick),
                    at(tick),
                    t,
                    t + row_h * len(group),
                    c="#b7b7b7" if tick == 0 else "#d8d8d8",
                    lw=0.46,
                )
            ref(at(0.10), at(0.10), t, t + row_h * len(group))
            for txt, v0, v1 in group:
                y = t + row_h / 2
                texts.append((label(left + 5, y, txt), start, txt))
                before(at(v0), y - 2.9)
                after(at(v1), y + 2.9)
                label(num1, y, f"{v0:.3f}", 8.05, False, "center")
                label(num2, y, f"{v1:.3f}", 8.05, False, "center")
                t += row_h
        assert abs(t - H + 3) < 0.01

    panel(4, plotted[:4])
    panel(379, plotted[4:])
    line(3, W - 3, H - 1.0, H - 1.0, c="#121212", lw=0.75)
    fig.canvas.draw()
    assert len(texts) == 44
    assert (
        min(
            start - el.get_window_extent().x1 / fig.dpi * 72 for el, start, txt in texts
        )
        > 0
    )
    for ext in ("pdf", "png"):
        fig.savefig(
            OUT / f"eFigure_2_Covariate_balance.{ext}", dpi=450, facecolor="white"
        )


if __name__ == "__main__":
    main()

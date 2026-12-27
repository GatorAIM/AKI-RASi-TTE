"""Plot subgroup estimates of 30-day all-cause mortality and risk differences."""


def main():
    from common import paths

    FONTS, OUT, INPUT = paths(__doc__, requires_input=True)

    import json
    import re
    from collections import OrderedDict
    from decimal import ROUND_HALF_UP, Decimal

    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    from matplotlib import font_manager
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.transforms import blended_transform_factory
    from PIL import Image

    selected = json.loads(INPUT.read_text(encoding="utf-8"))
    cohort_n = selected["All-cause mortality"]["n"]
    if not isinstance(cohort_n, int) or cohort_n <= 0:
        raise ValueError("The overall cohort size must be a positive integer.")
    for row in selected.values():
        if not isinstance(row["n"], int) or not 0 < row["n"] <= cohort_n:
            raise ValueError(
                "Subgroup counts must be positive and no greater than the cohort size."
            )
        if not all(
            0 <= float(row[k]) <= 100 for k in ("continuation", "discontinuation")
        ):
            raise ValueError("Both adjusted risks must be percentages.")

    def count_pct(n):
        percent = (Decimal(n) * 100 / cohort_n).quantize(
            Decimal("0.1"), rounding=ROUND_HALF_UP
        )
        return f"{n:,} ({percent})"

    order = {
        "Overall": [("All-cause mortality", "Overall")],
        "Age, y": [("Age <70 y", "<70"), ("Age ≥70 y", "≥70")],
        "Recorded sex": [("Female", "Female"), ("Male", "Male")],
        "Recorded race": [(f"Race, {v}", v) for v in ("White", "Black", "Other")],
        "AKI acquisition": [
            ("CA-AKI", "Community-acquired AKI (0–1 d)"),
            ("HA-AKI", "Hospital-acquired AKI (≥2 d)"),
        ],
        "AKI stage at onset": [("AKI stage 1", "1"), ("AKI stages 2–3", "2–3")],
        "Baseline eGFR, mL/min/1.73 m²": [
            ("Baseline eGFR <45", "30 to <45"),
            ("Baseline eGFR ≥45", "≥45"),
        ],
        "Day 0 mean systolic BP, mm Hg": [
            (f"D0 mean SBP {v} mm Hg", v) for v in ("<110", "110 to <140", "≥140")
        ],
        "Evidence of RASi use before AKI": [
            ("Preadmission RASi evidence", "Any preadmission record"),
            ("Inpatient RASi evidence only", "Inpatient record only"),
        ],
        "Recorded RASi class before AKI": [
            ("Prior ACEI only", "ACE inhibitor only"),
            ("Prior ARB only", "ARB only"),
        ],
        "Atherosclerotic cardiovascular disease": [
            ("ASCVD documented", "Documented ASCVD"),
            ("ASCVD undocumented", "No documented ASCVD"),
        ],
        "Heart failure": [
            ("HF documented", "Documented HF"),
            (
                "HF undocumented, prior diagnosis record",
                "No documented HF,\n    with prior-year diagnosis records",
            ),
            (
                "HF undocumented, no prior diagnosis record",
                "No documented HF,\n    without prior-year diagnosis records",
            ),
        ],
        "Diabetes": [
            ("Diabetes documented", "Documented diabetes"),
            ("Diabetes undocumented", "No documented diabetes"),
        ],
        "Chronic kidney disease": [
            ("CKD diagnosis documented", "Documented CKD"),
            ("CKD diagnosis undocumented", "No documented CKD"),
        ],
        "Cancer": [
            ("Cancer documented", "Documented cancer"),
            ("Cancer undocumented", "No documented cancer"),
        ],
        "Age-free Charlson Comorbidity Index": [
            (f"CCI {v}", v) for v in ("0", "1–2", "≥3")
        ],
    }
    groups = OrderedDict()
    for section, levels in order.items():
        for key, lab in levels:
            r = selected.pop(key)
            if r["p"] is None:
                lab += "*"
                rd, lo, hi = r["rd_ci"], None, None
            else:
                rd, lo, hi = re.fullmatch(
                    r"([+-]?[\d.]+) \(([+-]?[\d.]+) to ([+-]?[\d.]+)\)", r["rd_ci"]
                ).groups()
                assert 0 < float(r["p"]) <= 1
            c, d = r["continuation"], r["discontinuation"]
            assert abs(float(c) - float(d) - float(rd)) < 0.015
            entry = dict(
                dimension=section,
                level=lab,
                person_trials=r["n"],
                rd_pp=rd,
                rd_ci95_lower_pp=lo,
                rd_ci95_upper_pp=hi,
                continuation_risk_pct=c,
                discontinuation_risk_pct=d,
                nominal_p=r["p"],
            )
            groups.setdefault(section, []).append(entry)
    if selected:
        raise ValueError(
            "Unexpected subgroup keys. Supply only the rows specified in order."
        )
    for filename in [
        "Times New Roman.ttf",
        "Times New Roman Italic.ttf",
        "Times New Roman Bold.ttf",
        "Times New Roman Bold Italic.ttf",
    ]:
        font_manager.fontManager.addfont(str(FONTS / filename))
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "text.color": "black",
            "font.size": 10.0,
            "axes.edgecolor": "black",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )

    def pshow(s):
        p = Decimal(s)
        if p < Decimal(".001"):
            return "<.001"
        if p > Decimal(".99"):
            return ">.99"
        scale = Decimal(".001") if p < Decimal(".01") else Decimal(".01")
        return str(p.quantize(scale, rounding=ROUND_HALF_UP)).lstrip("0")

    def s2(s):
        return f"{float(s):.2f}".replace("-", "−")

    size = (10.35, 13.10)
    fig = plt.figure(figsize=size, dpi=150)
    yspan = 0
    rows = []
    for g, rs in groups.items():
        if g != "Overall":
            yspan += 0.40
            rows.append((yspan + 0.50, g, None))
            yspan += 1.03
        for r in rs:
            label = r["level"]
            height = 1.88 if "\n" in label else 1.0
            rows.append((yspan + height / 2 - 0.02, label, r))
            yspan += height
    # Keep the top edge fixed and reserve only the space needed by the x-axis.
    ax = fig.add_axes([0.565, 0.051, 0.193, 0.884])
    ax.set(xlim=(-7, 7), ylim=(yspan, 0), yticks=[], xticks=[-6, -4, -2, 0, 2, 4, 6])
    ax.tick_params(
        axis="x",
        top=False,
        bottom=True,
        direction="out",
        length=3,
        pad=3,
        labelsize=9.75,
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.65)
    ax.set_xlabel(
        "Continuation − discontinuation\n(percentage points)", size=10.2, labelpad=4.5
    )
    ax.axvline(0, color="black", lw=0.7, dashes=(3, 3), zorder=0)
    transform = blended_transform_factory(fig.transFigure, ax.transData)
    tw = []

    def h(x, y, t, ha="center", sz=10.45):
        fig.text(x, y, t, ha=ha, va="center", weight="bold", size=sz)

    h(0.012, 0.953, "Subgroup", "left")
    h(0.306, 0.953, "No. (%)")
    h(0.464, 0.979, "Adjusted risk, %")
    h(0.404, 0.953, "Continuation", sz=10.3)
    h(0.508, 0.953, "Discontinuation", sz=10.3)
    h(0.658, 0.953, "Risk difference")
    h(0.842, 0.953, "Difference (95% CI), pp")
    fig.text(
        0.953,
        0.953,
        "P",
        ha="right",
        va="center",
        weight="bold",
        size=10.45,
        fontstyle="italic",
    )
    h(0.957, 0.953, "value", ha="left")
    for x1, x2, y in [(0.356, 0.56, 0.9675), (0.012, 0.994, 0.938)]:
        fig.add_artist(
            Line2D([x1, x2], [y, y], color="black", lw=0.65, transform=fig.transFigure)
        )
    for y, label, r in rows:
        ov = r is not None and r["dimension"] == "Overall"
        left = 0.012 if r is None or ov else 0.020
        t = ax.text(
            left,
            y,
            label,
            linespacing=1.04,
            va="center",
            ha="left",
            transform=transform,
            clip_on=False,
            weight="bold" if r is None or ov else "normal",
            size=10.8 if r is None else 10.65,
        )
        tw.append((t, r))
        if r is None:
            continue
        pt = float(r["rd_pp"])
        if r["rd_ci95_lower_pp"] is not None:
            low = float(r["rd_ci95_lower_pp"])
            high = float(r["rd_ci95_upper_pp"])
            assert -7 < low <= pt <= high < 7
            ax.hlines(y, low, high, color="black", lw=0.95, zorder=2)
            ax.vlines([low, high], y - 0.15, y + 0.15, color="black", lw=0.75, zorder=2)
            rd_text = f"{s2(pt)} ({s2(low)}, {s2(high)})"
            p_text = pshow(r["nominal_p"])
        else:
            assert r["nominal_p"] is None and -7 < pt < 7
            rd_text, p_text = s2(pt), "—"
        ax.plot(
            pt,
            y,
            marker="D" if ov else "s",
            markersize=4.5 if ov else 4.05,
            color="black",
            markeredgewidth=0.4,
            zorder=4,
        )
        cell_values = [
            (0.306, count_pct(r["person_trials"])),
            (0.404, r["continuation_risk_pct"]),
            (0.508, r["discontinuation_risk_pct"]),
            (0.842, rd_text),
            (0.968, p_text),
        ]
        for x, t in cell_values:
            ax.text(
                x,
                y,
                t,
                ha="center",
                va="center",
                transform=transform,
                clip_on=False,
                size=10.65,
                weight="bold" if ov else "normal",
            )
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    assert ax.xaxis.label.get_window_extent(ren).y0 > 0
    for (first, _), (second, _) in zip(tw, tw[1:]):
        assert first.get_window_extent(ren).y0 >= second.get_window_extent(ren).y1, (
            first.get_text(),
            second.get_text(),
        )
    for t, r in tw:
        right = t.get_window_extent(ren).x1 / fig.bbox.width
        assert right < (0.258 if r is not None else 0.50), (t.get_text(), right)
    png = OUT / "Figure_4_Mortality_by_subgroup.png"
    fig.savefig(png.with_suffix(".pdf"))
    fig.savefig(png, dpi=330)
    # PNG keeps the numeric geometry and is genuinely single-channel grayscale.
    with Image.open(png) as im:
        a = np.asarray(im)
        assert np.array_equal(a[:, :, 0], a[:, :, 1]) and np.array_equal(
            a[:, :, 0], a[:, :, 2]
        )
        gray = im.convert("L")
    gray.save(png, dpi=(330, 330), optimize=True)


if __name__ == "__main__":
    main()

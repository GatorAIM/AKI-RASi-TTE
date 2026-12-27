"""Draw cohort selection and strategy assignment from sequential counts."""


def main():
    from common import paths

    FONTS, OUT, INPUT = paths(__doc__, requires_input=True)

    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen.canvas import Canvas

    WIDTH, HEIGHT = 510, 384
    PRINT_SCALE = 0.85
    reasons = (
        "Index inpatient stay could not be verified",
        "SCr criteria for AKI not met",
        "Age <18 years",
        "Death by day 0 or uncertain death timing",
        "Discharge before day 1 or uncertain stay dates",
        "Baseline eGFR <30 mL/min/1.73 m² or missing",
        "Prior RASi or hemodynamic criteria unmet",
        "Death on or before day 0",
    )
    counts = [int(v) for v in INPUT.read_text(encoding="utf-8").split()]
    if (
        len(counts) != len(reasons) + 1
        or min(counts) < 0
        or sum(counts[1:]) >= counts[0]
    ):
        raise ValueError(
            "Expected the number screened and eight sequential exclusion counts, leaving a positive cohort."
        )
    EXCLUSIONS = list(zip(counts[1:], reasons, strict=True))
    screened = counts[0]
    aki = screened - sum(counts[1:3])
    baseline = aki - sum(counts[3:7])
    treated = baseline - counts[7]
    eligible = treated - counts[8]

    def render(destination, fonts):
        for font, filename in (
            ("Times New Roman", "Times New Roman.ttf"),
            ("Times New Roman-Bold", "Times New Roman Bold.ttf"),
        ):
            pdfmetrics.registerFont(TTFont(font, str(fonts / filename)))
        aki_exclusions = EXCLUSIONS[:2]
        clinical_exclusions = EXCLUSIONS[2:6]
        treatment_exclusions = EXCLUSIONS[6:]
        stem = destination / "Figure_2_Cohort_selection"
        canvas = Canvas(
            str(stem.with_suffix(".pdf")),
            pagesize=(467 * PRINT_SCALE, HEIGHT * PRINT_SCALE),
            initialFontName="Times New Roman",
        )
        canvas.setTitle("Flow chart of the study population")
        canvas.scale(PRINT_SCALE, PRINT_SCALE)

        def label(
            x, y, bold="", regular="", *, center=False, size=10.25, bounds=(0, WIDTH)
        ):
            prefix_width = pdfmetrics.stringWidth(bold, "Times New Roman-Bold", size)
            width = prefix_width + pdfmetrics.stringWidth(
                regular, "Times New Roman", size
            )
            left = x - width / 2 if center else x
            assert bounds[0] <= left and left + width <= bounds[1], (
                bold,
                regular,
                left,
                width,
                bounds,
            )
            canvas.setFillGray(0.04)
            if bold:
                canvas.setFont("Times New Roman-Bold", size)
                canvas.drawString(left, HEIGHT - y, bold)
            if regular:
                canvas.setFont("Times New Roman", size)
                canvas.drawString(left + prefix_width, HEIGHT - y, regular)
            return left + width

        def box(x, top, w, h, lines):
            canvas.setStrokeGray(0.20)
            canvas.setLineWidth(0.58)
            canvas.rect(x, HEIGHT - top - h, w, h, stroke=1, fill=0)
            baseline = top + h / 2 - (len(lines) - 1) * 6.35 + 3.4
            for prefix, tail in lines:
                label(
                    x + w / 2,
                    baseline,
                    prefix,
                    tail,
                    center=True,
                    bounds=(x + 3, x + w - 3),
                )
                baseline += 12.7

        def line(x1, y1, x2, y2):
            canvas.setStrokeGray(0.13)
            canvas.setLineWidth(0.62)
            canvas.line(x1, HEIGHT - y1, x2, HEIGHT - y2)

        def arrow(x1, y1, x2, y2):
            assert x1 == x2 or y1 == y2
            dx, dy = (int(x2 > x1) - int(x2 < x1), int(y2 > y1) - int(y2 < y1))
            base_x, base_y = x2 - 4.4 * dx, y2 - 4.4 * dy
            line(x1, y1, base_x, base_y)
            head = canvas.beginPath()
            head.moveTo(x2, HEIGHT - y2)
            head.lineTo(base_x + 2.0 * dy, HEIGHT - (base_y + 2.0 * dx))
            head.lineTo(base_x - 2.0 * dy, HEIGHT - (base_y - 2.0 * dx))
            head.close()
            canvas.setFillGray(0.13)
            canvas.drawPath(head, stroke=0, fill=1)

        # Screen patients through day 0. Each eligible patient contributes one person-trial at time zero.
        spine = 226
        x = spine + 12

        def checkpoint(top, height, count, copy):
            box(spine - 149, top, 298, height, [(f"{count:,}", " " + copy)])

        def stage(y, title, exclusions):
            count = sum(n for n, _ in exclusions)
            number_x = label(x, y, title, "  (", size=10)
            label(number_x, y, f"{count:,}", " excluded)", size=10)

        def reasons(y, exclusions):
            for i, (n, reason) in enumerate(exclusions):
                label(
                    x,
                    y + 12 * i,
                    f"{n:,}",
                    " " + reason,
                    size=9.35,
                    bounds=(x, WIDTH - 4),
                )

        checkpoint(4, 27, screened, "unique patients from the study network")
        arrow(spine, 31, spine, 79)
        stage(44, "1. AKI ascertainment", aki_exclusions)
        reasons(57, aki_exclusions)
        checkpoint(79, 23, aki, "patients with AKI")

        arrow(spine, 102, spine, 175)
        stage(115, "2. Baseline clinical eligibility", clinical_exclusions)
        reasons(129, clinical_exclusions)
        checkpoint(175, 23, baseline, "patients meeting baseline clinical criteria")

        arrow(spine, 198, spine, 233)
        stage(211, "3. RASi eligibility", treatment_exclusions)
        reasons(224, treatment_exclusions[:1])
        checkpoint(233, 23, treated, "patients meeting RASi and hemodynamic criteria")

        arrow(spine, 256, spine, 280)
        reasons(271, treatment_exclusions[1:])
        checkpoint(280, 23, eligible, "eligible person-trials at time zero (day 1)")

        line(spine, 303, spine, 322)
        label(x, 316, regular="One clone per person-trial per strategy", size=9.5)
        line(113, 322, 339, 322)
        arrow(113, 322, 113, 333)
        arrow(339, 322, 339, 333)
        box(
            3,
            333,
            220,
            47,
            [
                (f"{eligible:,}", " person-trials (RASi discontinuation)"),
                ("", "Withhold RASi on days 1 and 2"),
                ("", "while hospitalized."),
            ],
        )
        box(
            229,
            333,
            220,
            47,
            [
                (f"{eligible:,}", " person-trials (RASi continuation)"),
                ("", "Give RASi on day 1 or, if still hospitalized"),
                ("", "and untreated at the start of day 2, on day 2."),
            ],
        )
        canvas.showPage()
        canvas.save()

    render(OUT, FONTS)


if __name__ == "__main__":
    main()

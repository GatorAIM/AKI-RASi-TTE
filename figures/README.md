# Figure scripts

These scripts draw the study design and display aggregate estimates supplied by the analyst. They do not fit models. This directory contains no patient records, study results, rendered figures or fonts.

## Environment

Use Python 3.10 or later with Matplotlib 3.6 or later, NumPy, Pillow and ReportLab. Provide licensed Times New Roman files named `Times New Roman.ttf`, `Times New Roman Bold.ttf`, `Times New Roman Italic.ttf` and `Times New Roman Bold Italic.ttf` in one directory. The scripts run without a graphical display.

Run commands from this directory. Set `FONTS` and `OUT` to the font directory and a private output directory outside the repository. Set `AGG` to a directory of authorized aggregate inputs for the last four commands.

```sh
python figure_1.py  --fonts "$FONTS" --output "$OUT"
python efigure_1.py --fonts "$FONTS" --output "$OUT"
python figure_2.py  --fonts "$FONTS" --output "$OUT" --input "$AGG/flow.txt"
python figure_3.py  --fonts "$FONTS" --output "$OUT" --input "$AGG/risks.txt"
python figure_4.py  --fonts "$FONTS" --output "$OUT" --input "$AGG/subgroups.json"
python efigure_2.py --fonts "$FONTS" --output "$OUT" --input "$AGG/balance.txt"
```

Figure 1 (timeline) and Supplementary Figure 1 (causal diagram) require no data. All scripts write a PDF. The Matplotlib scripts also write a PNG. Rerunning a script replaces its outputs.

## Aggregate input formats

Use UTF-8. Plain-text files have whitespace-separated fields and no header. File names are arbitrary.

- **Figure 2, cohort flow.** Supply nine nonnegative integers without thousands separators. The first is the number screened. The next eight are sequential exclusion counts in the order of the `reasons` tuple in the script. Remaining counts are calculated by subtraction. Each eligible person contributes a clone to each strategy.
- **Figure 3, mortality.** One row per day from 1 through 90 in order. Columns are day, cumulative risk under continuation and cumulative risk under discontinuation. Supply nondecreasing fractions between 0 and 1. The plot converts risks to percentages and subtracts discontinuation from continuation.
- **Figure 4, subgroup analysis.** Supply a JSON object keyed by the first element of each pair in the script's `order` mapping. Include exactly those keys. Each value contains `n` (positive integer), `continuation` and `discontinuation` (decimal strings in percent, without a percent sign), `rd_ci` (string formatted as `RD (LOW to HIGH)` in percentage points, using ASCII minus signs) and `p` (decimal string). The interval is the 95% confidence interval for continuation minus discontinuation. For a point estimate alone, use a numeric string for `rd_ci` and JSON null for `p`. An asterisk marks these rows. Estimates and bounds must lie strictly between −7 and 7 percentage points on this fixed scale.
- **Supplementary Figure 2, day 3 balance.** Each row contains a key, the absolute standardized difference before weighting and the absolute standardized difference after weighting. Supply every entry in the script's `keys` lists once, plus `scr_change` for the change in peak serum creatinine from day 0 to day 1. Both differences must be within the plotted range of 0 to 0.8.

# RASi continuation versus discontinuation after acute kidney injury

Analysis code for **Renin-Angiotensin System Inhibitor Continuation vs Discontinuation After Acute Kidney Injury**.

The study emulates a target trial among hospitalized adults with acute kidney injury (AKI) and prior use of a renin–angiotensin system inhibitor (RASi). The primary outcome is 30-day all-cause mortality. The analysis compares two strategies during the first two days after AKI onset. Risk differences are calculated as continuation minus discontinuation.

## Run the synthetic example

Use Python 3.13 or 3.14. From the repository root, run the following commands in a POSIX shell.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -I -B examples/synthetic_mortality.py
bash scripts/test_local.sh
```

The example generates a cohort in memory with a known risk difference. It uses five identical completed inputs to test the estimator. The tests exercise the imputation algorithm, convergence checks and donor selection separately. The example and tests require no study files or database credentials.

The core tests were run with Python 3.13.2 and 3.14.2, NumPy 2.5.5, SciPy 1.18.1, statsmodels 0.15.0 and DuckDB 1.5.6. Optional plotting dependencies and instructions are in [figures](figures/README.md).

## Study analysis

Day 0 is the date of AKI onset. Follow-up begins on day 1. Each eligible person contributes one clone to each strategy. The continuation strategy specifies administration on day 1 or, if still hospitalized and untreated, on day 2. The discontinuation strategy specifies withholding RASi on both days while hospitalized. Artificial censoring accounts for deviations from each assigned strategy.

| Question | Code |
| --- | --- |
| How were AKI and baseline kidney function defined? | [Creatinine criteria](src/tte_acei_arb/rough_aki.py), [protocol baseline](src/tte_acei_arb/protocol_baseline.py), [baseline eGFR](src/tte_acei_arb/formal_egfr.py) |
| Who was eligible and how was exposure classified? | [Eligibility](src/tte_acei_arb/ccw_eligibility.py), [prior exposure](src/tte_acei_arb/ccw_expanded_history.py), [strategy rules](src/tte_acei_arb/ccw_exposure.py) |
| How were baseline characteristics summarized? | [Recorded administration groups and descriptive statistics](scripts/export_expanded_table1.py), [comorbidity index](src/tte_acei_arb/ccw_charlson.py), [concomitant medications](scripts/table1_comedications.py) |
| What information was available at each decision? | [Covariate lists](scripts/specification.py), [feature coding](src/tte_acei_arb/ccw_m1_features.py), [imputation groups](scripts/m1_3843_groups.py) |
| How were missing values handled? | [Joint imputation](src/tte_acei_arb/ccw_joint_imputation.py), [conditional donors](scripts/m1_d0_minimum_donor.py), [primary imputation](scripts/m1_mortality_3843_impute.py) |
| How were outcomes and follow-up determined? | [Observation windows](src/tte_acei_arb/ccw_rebuilt_ehr_window.py), [endpoint evidence](src/tte_acei_arb/ccw_rebuilt_fit_evidence.py), [cardiovascular events](src/tte_acei_arb/ccw_mace_inputs.py), [kidney outcomes](src/tte_acei_arb/ccw_kidney_evidence.py) |
| How were risks and uncertainty estimated? | [Analysis interface](scripts/analysis.py), [mortality](scripts/m1_mortality_3843_fit.py), [other outcomes](scripts/m1_3843_endpoints.py), [weights and cumulative incidence](src/tte_acei_arb/ccw_secondary_working.py), [clustered variance](src/tte_acei_arb/ccw_expanded_cluster.py) |
| How were balance and subgroups assessed? | [Day 3 balance](scripts/m1_mortality_3843_balance.py), [subgroup definitions](scripts/m1_analysis_sens.py), [AKI timing](scripts/run_ccw_m1_onset.py), [pooled stages 2 and 3](scripts/run_ccw_m1_aki23.py) |

The primary analysis uses 38 baseline covariate domains for the first treatment decision. The second decision adds five day 1 domains. The imputation model uses a common direct site intercept for day 1 mean systolic blood pressure. For missing day 0 minimum systolic blood pressure, the conditional donor procedure applies a measured minimum-to-mean ratio to the completed mean.

The [reporting horizons](scripts/run_ccw_m1_analysis.py) cover 11 outcomes through day 90. The evidence schema retains longer histories for some outcomes. The estimator uses weighted cumulative incidence, original-person clustering conditional on fitted weights, and pooling across five imputations. The reporting checks evaluate the effective sample size and interval event count in each arm.

## Sensitivity analyses

| Analysis | Implementation |
| --- | --- |
| Censoring before same-day events and daily weight truncation at the 1st and 99th percentiles, evaluated separately | [Risk-set analyses](scripts/m1_3843_variants.py) |
| Nonlinear creatinine terms for the day 2 decision, E-values and the day 8 landmark | [Creatinine model](src/tte_acei_arb/ccw_d90_renal_splines.py), [E-values](scripts/ccw_d90_mortality_evalues.py), [mortality course](src/tte_acei_arb/ccw_d90_mortality_course.py) |
| Sequential trials with entry on day 1 or day 2 | [Trial construction](src/tte_acei_arb/ccw_nie_trials.py), [estimation](scripts/m1_3843_nie.py), [paired weight diagnostics](scripts/run_ccw_m1_nie_trim.py) |
| Exclusion of documented treatment limitations, alternative coding of conditions present on admission, two outpatient creatinine analyses and continuity of care | [Cohort definitions](scripts/m1_s1_s5_cohorts.py), [history checks](scripts/m1_feasibility_history.py), [refitting](scripts/run_ccw_m1_s1_s5.py) |

Sequential trials restart follow-up at each entry and account for repeated participation. The reported 30-day estimate uses post hoc truncation of cumulative weights at the 1st and 99th percentiles after a low effective sample size was identified. The 90-day estimate uses the original weights. The code retains both specifications at both horizons and checks earlier risk sets.

## Scope and data access

This source release contains the analytical functions used in the study, portable interfaces, synthetic tests and figure scripts. It omits institution-specific data ingestion, computing-cluster launchers, internal archive checks, clinical data, fitted objects and study results. Inputs for reproducing the numerical findings require separate authorization from the relevant data custodians. The [input guide](INPUTS.md) describes the expected structures and external vocabulary resources.

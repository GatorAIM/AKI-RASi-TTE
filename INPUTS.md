# Analysis inputs

This guide describes the plain Python interface for methodological review. It is an informal, nonexhaustive data dictionary. The functions accept prepared Python objects. Server orchestration and access to clinical systems are outside its scope. Use synthetic inputs only. This review package does not authorize processing actual patient records.

## Cohort and time

Supply `rows` as a nonempty list of dictionaries, one per eligible person before cloning. Each row has a unique string `patient_id` and a unique positive integer `person_trial_id`. Use consistent keys across all inputs.

| Field | Meaning |
| --- | --- |
| `index_roster` | Source and encounter identifiers, plus `admission_day`, `AKI_day` and `discharge_day` as integer calendar ordinals. Admission precedes or coincides with acute kidney injury (AKI) onset. Discharge follows onset. |
| `C0`, `L1` | Clinical history through onset (day 0) and measurements on day 1, respectively. Day 1 starts follow-up. Event days are offsets from AKI onset. |
| `m1_covariates` | All keys in `ccw_m1_features.FIELD_SET`. Preserve explicit categories for uncertainty in medication and diagnosis records. |
| Strategy and observation fields | Daily dose ascertainment, strategy-specific stopping days and reasons, hospital status at the start of day 2, verified hospital span, death timing, contact dates and observation periods. |

Upstream derivations link admissions, diagnoses, medication histories, vital signs, laboratory measurements, procedures and death evidence. `ccw_rebuilt_fit_evidence.make_row` assembles both strategy histories. `ccw_rebuilt_ehr_window` determines the mortality observation window from hospital and laboratory contacts independently of death. The inclusive administrative cutoff is May 1, 2026.

## Endpoint evidence

`definition` specifies the outcome, analysis mode (`time_to_first` or `fixed_assessment`), evidence horizon, ascertainment assumptions and administrative cutoff. Its `people` mapping uses stringified person-trial identifiers. Entries record eligibility and, as applicable, the observation end and reason, target and competing event days, same-day ordering and assessment completeness. Use the endpoint-specific observation rules in `ccw_rebuilt_inventory`. Missing assessments and observed absence of an event are distinct.

## Model inputs

The `lock` mapping lists `D1_baseline_covariates` and `D2_decision_covariates` before projection. The prepared schema contains 38 and 44 domains. Projection removes day 1 minimum systolic blood pressure (SBP) before imputation and fitting. Day 2 adds day 1 mean SBP, potassium, serum creatinine (SCr), intravenous vasopressor use and other oral medication use to the 38 baseline domains.

Use `None` for missing numeric imputation targets. Supply paired SBP summaries together, with a positive minimum no greater than the mean. Conditional donor imputation reconstructs missing day 0 minima. Imputation auxiliaries stay separate from weighting covariates.

- **Mortality.** `m1_mortality_3843_fit.fit(rows, definition, groups, flat, draws)` requires a 365-day evidence horizon and reporting horizons of 30 and 90 days. `groups` separates `endpoint_C0_only` and `endpoint_D2_required`. Each contains ordered inputs, targets, predictors and domain metadata. `checked_flat` validates the partition and returns features keyed by integer trial ID. Supply five completed draws per group in matching order, preserving observed values.
- **Other endpoints.** `m1_3843_endpoints.analyze(stage, task, rows, definition, lock, frozen=None, daily=None)` selects the endpoint-specific population and builds fresh imputation groups. Some subgroup tasks require additional membership evidence.
- **Mortality restrictions and recoding.** `m1_s1_s5_cohorts.select_cohort(scenario, rows, connection)` returns rows for subsequent fitting. S1 and S2 use present-on-admission indicators and accept `None` for the connection. S3 and S4 require synthetic DuckDB relations `rough_scr`, `rough_dx` and `rough_demo` for outpatient SCr 7–365 days before admission. S4 recalculates baseline kidney function and stage while retaining onset. S5 uses `rough_dx` and `rough_readmissions` to identify two distinct ambulatory dates at the admitting source in the preceding year, including one more than 30 days before admission.
- **Sequential trials.** `m1_3843_nie.fit(rows, evidence)` requires integer trial IDs mapped to days 1 and 2, each coded `dose`, `no_dose` or `unknown`. Day 2 reentry requires a day 1 dose, survival, ongoing hospitalization and calendar eligibility. Each entry restarts follow-up. This analysis builds its own imputation groups.

## Calling the analysis functions

Add the repository's `src` and `scripts` directories to the Python import path. For example, run `export PYTHONPATH="$PWD/src:$PWD/scripts"` from the repository root before starting Python. The isolated example and test runner configure their own import paths.

- Use `build_rough_aki(connection, protocol_pilot=True)` for the study's creatinine algorithm. The default branch of the low-level helper retains an earlier development definition. In `ccw_expanded_history.eligibility_sets`, combine the preadmission and inpatient evidence pathways before applying day 0 blood pressure and intravenous vasopressor exclusions.
- Call `analysis.endpoint(name, rows, definition)` with a name from `run_ccw_m1_analysis.HORIZONS`. The mortality function returns diagnostics if imputation fails. The other ten tasks each construct their own eligible population. The integer days in the underlying evidence template can extend beyond the reporting horizon.
- For subgroups and alternative specifications, use `m1_3843_endpoints.analyze("sensitivity", task, rows, definition, specification.input_domains(), frozen=memberships)`. The task catalogue is in `m1_analysis_sens`. Where required, `memberships` maps topic to a dictionary of stringified trial IDs and group labels. The AKI timing analysis uses the dedicated refit with group-specific random seed offsets. Community-acquired AKI includes admission lags 0 and 1. Hospital-acquired AKI begins at lag 2.
- For S1 through S5, `analysis.mortality_scenario` restricts the evidence dictionary to the selected cohort and rechecks event and risk-set membership before refitting. Its default output masks event and risk-set counts. For the separate daily-entry design, `analysis.sequential_mortality` returns both weighting specifications and the two contrasts selected for reporting.
- The synthetic examples construct inputs in memory. See [mortality](tests/test_m1_mortality_3843.py), [other outcomes](tests/test_m1_3843_remaining.py), [daily trial entries](tests/test_m1_3843_nie.py) and [outpatient history](tests/test_m1_s1_s5_cohorts.py). The descriptive exposure groups used in the baseline table are separate from the cloned strategies.

## External vocabulary resources

The repository includes study-specific clinical definitions and offline medication mapping code. It does not redistribute the source terminology releases, local code dictionaries or prepared lookup files. The medication builders use the November 2, 2026 RxNorm Current Prescribable Content archive and matching RxNav snapshots. Their checksums identify the required public releases.

- `build_rxnorm_acei_arb_reference.build(cache, cpc_zip, output)` takes paths to a directory containing the matching `allstatus_20261102.json` and `historical_ndcs_20261102.json` snapshots, the archive, and a destination CSV.
- `build_table1_comed_reference.build(catalog, archive_path, output)` takes paths to the matching all-status catalog, the archive and a gzip-compressed JSON destination. Set `TTE_MEDICATION_REFERENCE` to that destination for coded concomitant medication classification.

Keep external inputs and generated files outside the checkout. The synthetic tests exercise medication name matching without requiring the reference releases.

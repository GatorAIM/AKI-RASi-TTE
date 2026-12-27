MACE_DX_FAMILIES = (
    "acute_mi_family_other",
    "mi_type2",
    "mi_other_specified_type",
    "subsequent_acute_mi_family",
    "mi_icd9_initial_episode",
    "mi_icd9_episode_unspecified",
    "mi_icd9_subsequent_episode_of_care",
    "cerebral_infarction",
    "nontraumatic_subarachnoid_hemorrhage",
    "nontraumatic_intracerebral_hemorrhage",
    "other_nontraumatic_intracranial_hemorrhage",
    "stroke_unspecified",
    "heart_failure",
    "old_mi",
    "myocardial_injury_without_infarction",
    "tia_related_code_family",
    "cerebrovascular_sequelae",
)
_READMISSION_KEYS = "patient, source, index_encounter, encounter"
_READMISSION_KEY_COMPLETE = "patient IS NOT NULL AND source IS NOT NULL AND index_encounter IS NOT NULL AND encounter IS NOT NULL"


def _link_readmissions(connection):
    connection.execute("""
        CREATE OR REPLACE TEMP TABLE _mace_index_evidence AS
        SELECT patient, source, encounter,
               count(DISTINCT ROW(admit_date, discharge_date, admit_clock, discharge_clock,
                                  disposition, discharge_status)) AS variants,
               min(admit_date) AS admit_date, min(discharge_date) AS discharge_date,
               min(admit_clock) AS admit_clock, min(discharge_clock) AS discharge_clock,
               min(disposition) AS disposition, min(discharge_status) AS discharge_status
        FROM mace_index
        WHERE patient IS NOT NULL AND source IS NOT NULL AND encounter IS NOT NULL
        GROUP BY patient, source, encounter
    """)
    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE _mace_readmission_evidence AS
        WITH acute_keys AS (
            SELECT DISTINCT {_READMISSION_KEYS} FROM mace_readmission
            WHERE encounter_type IN ('IP', 'EI') AND {_READMISSION_KEY_COMPLETE}
        )
        SELECT {_READMISSION_KEYS}, count(*) AS evidence_rows,
               count(DISTINCT ROW(index_admit_date, index_discharge_date, admit_date, discharge_date,
                                  admit_clock, discharge_clock, encounter_type, admitting_source)) AS variants,
               min(index_admit_date) AS index_admit_date, min(index_discharge_date) AS index_discharge_date,
               min(admit_date) AS admit_date, min(discharge_date) AS discharge_date,
               min(admit_clock) AS admit_clock, min(discharge_clock) AS discharge_clock,
               min(admitting_source) AS admitting_source
        FROM mace_readmission JOIN acute_keys USING ({_READMISSION_KEYS})
        GROUP BY {_READMISSION_KEYS}
    """)
    connection.execute("""
        CREATE OR REPLACE TEMP TABLE _mace_linked_readmissions AS
        SELECT r.*,
               CASE
                 WHEN r.variants > 1 THEN 'readmission_key_multiple_evidence_versions'
                 WHEN i.variants IS NULL THEN 'no_exact_index_match'
                 WHEN i.variants > 1 THEN 'index_key_multiple_evidence_versions'
                 WHEN r.encounter = r.index_encounter THEN 'same_index_encounter'
                 WHEN i.admit_date IS NULL OR i.discharge_date IS NULL OR r.admit_date IS NULL
                   THEN 'missing_required_date'
                 WHEN r.index_admit_date IS NULL OR r.index_discharge_date IS NULL
                   THEN 'readmission_index_date_witness_missing'
                 WHEN (r.index_admit_date, r.index_discharge_date) <> (i.admit_date, i.discharge_date)
                   THEN 'readmission_index_date_conflict'
                 WHEN i.discharge_date < i.admit_date OR r.discharge_date < r.admit_date
                   OR (i.discharge_date = i.admit_date AND i.admit_clock BETWEEN 1 AND 86399
                       AND i.discharge_clock BETWEEN 1 AND 86399 AND i.discharge_clock < i.admit_clock)
                   OR (r.discharge_date = r.admit_date AND r.admit_clock BETWEEN 1 AND 86399
                       AND r.discharge_clock BETWEEN 1 AND 86399 AND r.discharge_clock < r.admit_clock)
                   THEN 'reversed_stay_boundaries'
                 WHEN (i.disposition = 'A' AND i.discharge_status = 'EX')
                   OR (i.disposition = 'E' AND i.discharge_status = 'IP')
                   THEN 'index_disposition_status_contradiction'
                 WHEN i.disposition IS DISTINCT FROM 'A' THEN 'live_index_discharge_not_supported'
                 WHEN r.admit_date < i.discharge_date THEN 'readmission_before_index_discharge_day'
                 WHEN r.admit_date = i.discharge_date AND
                   (NOT coalesce(r.admit_clock BETWEEN 1 AND 86399, false)
                    OR NOT coalesce(i.discharge_clock BETWEEN 1 AND 86399, false))
                   THEN 'same_day_clock_unavailable_or_midnight'
                 WHEN r.admit_date = i.discharge_date AND r.admit_clock = i.discharge_clock
                   THEN 'same_day_clock_tie'
                 WHEN r.admit_date = i.discharge_date AND r.admit_clock < i.discharge_clock
                   THEN 'same_day_clock_before_index_discharge'
                 WHEN i.discharge_status = 'IP' OR r.admitting_source IN ('IP', 'IH') THEN 'transfer_hint'
                 ELSE 'candidate_after_recorded_live_discharge'
               END AS link_status,
               coalesce(i.discharge_status = 'IP' OR r.admitting_source IN ('IP', 'IH'), false)
                   AS transfer_hint,
               i.discharge_status IS NULL OR i.discharge_status IN ('NI', 'UN', 'OT')
                   OR r.admitting_source IS NULL OR r.admitting_source IN ('NI', 'UN', 'OT')
                   AS transfer_field_unknown
        FROM _mace_readmission_evidence r
        LEFT JOIN _mace_index_evidence i
          ON (r.patient, r.source, r.index_encounter) = (i.patient, i.source, i.encounter)
    """)

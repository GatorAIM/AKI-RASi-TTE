def _stage_intervals(connection, *, include_ingredient=False):
    # Keeping ingredients is opt-in: a same-day AMED with two ingredients
    # is a single date in the historical date-coverage diagnostics.
    ingredient = ", ingredient" if include_ingredient else ""
    linked_ingredient = ", p.ingredient" if include_ingredient else ""
    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE preadmission_coverage_intervals AS
        WITH pmed AS (
            SELECT DISTINCT stay_key, source, prescribing_id, ingredient, order_day, start_day,
                            end_day, days_supply, end_status, prn_status
            FROM prior_pmed
        ), versions AS (
            SELECT stay_key, source, prescribing_id,
                   count(DISTINCT ROW(ingredient, order_day, start_day, prn_status)) AS identity_versions,
                   count(DISTINCT ROW(end_day, days_supply, end_status)) AS duration_versions
            FROM pmed
            WHERE source IS NOT NULL AND prescribing_id IS NOT NULL
            GROUP BY stay_key, source, prescribing_id
        ), pmed_dates AS (
            SELECT p.*, s.admit_day, v.identity_versions, v.duration_versions,
                   greatest(p.start_day, p.order_day) AS prospective_start,
                   CASE WHEN p.days_supply > 0 THEN p.start_day::BIGINT + p.days_supply - 1 END AS supply_end
            FROM pmed p JOIN prior_stays s USING (stay_key)
            LEFT JOIN versions v ON v.stay_key = p.stay_key AND v.source = p.source
                                AND v.prescribing_id = p.prescribing_id
        ), orders AS (
            SELECT *, CASE
                       WHEN start_day IS NULL OR order_day IS NULL THEN 'unknown_start_or_order'
                       WHEN start_day >= admit_day OR order_day >= admit_day THEN 'not_before_admission'
                       WHEN identity_versions > 1 THEN 'conflicting_order_identity'
                       WHEN prn_status = 'as_needed' THEN 'as_needed_order'
                       WHEN end_status = 'unparsed' THEN 'unparsed_prescribed_end'
                       WHEN end_day < prospective_start OR supply_end < prospective_start
                         OR supply_end > 3652059 THEN 'inconsistent_prescribed_dates'
                       WHEN (duration_versions > 1 OR (end_day IS NULL AND supply_end IS NULL))
                         AND start_day < order_day THEN 'retrospective_start_without_duration'
                       WHEN duration_versions > 1 THEN 'conflicting_order_duration_start_only'
                       WHEN end_day IS NULL AND supply_end IS NULL THEN 'dated_start_only'
                       WHEN end_day IS NULL THEN 'days_supply'
                       WHEN supply_end IS NULL THEN 'prescribed_end'
                       WHEN end_day = supply_end THEN 'prescribed_end_and_supply_agree'
                       ELSE 'prescribed_end_and_supply_shorter'
                   END AS basis
            FROM pmed_dates
        ), pmed_intervals AS (
            SELECT *, CASE
                       WHEN basis IN ('conflicting_order_duration_start_only', 'dated_start_only')
                         THEN start_day
                       WHEN basis IN ('days_supply', 'prescribed_end', 'prescribed_end_and_supply_agree',
                                      'prescribed_end_and_supply_shorter')
                         THEN least(end_day, supply_end)
                     END AS projected_end
            FROM orders
        ), linked_orders AS (
            SELECT stay_key, source, prescribing_id, ingredient, order_day, start_day,
                   min(end_day) FILTER (WHERE basis IN (
                       'days_supply', 'prescribed_end', 'prescribed_end_and_supply_agree',
                       'prescribed_end_and_supply_shorter'
                   )) AS prescribed_end_day
            FROM pmed_intervals
            WHERE identity_versions = 1 AND basis NOT IN (
                'unknown_start_or_order', 'not_before_admission', 'as_needed_order',
                'conflicting_order_identity', 'inconsistent_prescribed_dates'
            )
            GROUP BY stay_key, source, prescribing_id, ingredient, order_day, start_day
        ), linked_dispensing AS (
            SELECT DISTINCT d.stay_key, d.fill_day{linked_ingredient},
                   greatest(d.fill_day, p.start_day) AS projected_start,
                   least(p.prescribed_end_day,
                         d.fill_day::BIGINT + greatest(1, coalesce(d.days_supply, 1)) - 1) AS projected_end,
                   CASE
                       WHEN p.stay_key IS NULL THEN 'no_usable_exact_prescription_link'
                       WHEN d.fill_day < p.order_day THEN 'fill_precedes_linked_order'
                       WHEN d.days_supply > 0 AND d.fill_day::BIGINT + d.days_supply - 1 > 3652059
                           THEN 'invalid_supply_end'
                       WHEN d.days_supply > 0 THEN 'days_supply'
                       ELSE 'dated_fill_only'
                   END AS basis
            FROM prior_dmed d LEFT JOIN linked_orders p USING (stay_key, source, prescribing_id)
        ), mapped_dispensing AS (
            SELECT DISTINCT d.stay_key, d.ingredient, d.fill_day,
                   greatest(d.fill_day, d.linked_start_day) AS projected_start,
                   least(p.prescribed_end_day,
                         d.fill_day::BIGINT + greatest(1, coalesce(d.days_supply, 1)) - 1) AS projected_end,
                   CASE
                       WHEN linked_order_timing = 'precedes_linked_order' THEN 'fill_precedes_linked_order'
                       WHEN linked_prn_status = 'as_needed' THEN 'as_needed_order'
                       WHEN days_supply > 0 AND fill_day::BIGINT + days_supply - 1 > 3652059
                           THEN 'invalid_supply_end'
                       WHEN days_supply > 0 THEN 'days_supply'
                       ELSE 'dated_fill_only'
                   END AS basis
            FROM prior_dmed_mapped d LEFT JOIN linked_orders p
              ON d.linked_order_timing = 'at_or_after_linked_order'
             AND p.stay_key = d.stay_key AND p.source = d.source AND p.prescribing_id = d.prescribing_id
             AND p.ingredient = d.ingredient
        ), intervals AS (
            SELECT stay_key, 'pmed' AS evidence_source, order_day AS record_day,
                   prospective_start AS projected_start, projected_end, basis{ingredient}
            FROM pmed_intervals
            UNION ALL
            SELECT stay_key, 'dmed_linked', fill_day, projected_start,
                   CASE WHEN basis IN ('days_supply', 'dated_fill_only') THEN projected_end END, basis{ingredient}
            FROM linked_dispensing
            UNION ALL
            SELECT stay_key, 'dmed_mapped', fill_day, projected_start,
                   CASE WHEN basis IN ('days_supply', 'dated_fill_only') THEN projected_end END, basis{ingredient}
            FROM mapped_dispensing
            UNION ALL
            SELECT DISTINCT stay_key, 'amed', day, day, day, 'recorded_administration'{ingredient}
            FROM prior_amed_history
        ), clipped AS (
            SELECT i.*, s.aki_path,
                   s.admit_day - 30 AS window_start,
                   greatest(i.projected_start, s.admit_day - 30, 1) AS overlap_start,
                   least(i.projected_end, s.admit_day - 1) AS overlap_end
            FROM intervals i JOIN prior_stays s USING (stay_key)
        )
        SELECT *, coalesce(projected_end >= projected_start AND overlap_end >= overlap_start, false) AS in_window
        FROM clipped
    """)

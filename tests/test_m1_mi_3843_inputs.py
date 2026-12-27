import m1_mi_3843_inputs as lock  # noqa: F401 - shared by synthetic fixtures
from test_ccw_expanded_adjustment import expanded_fixture
from test_m1_model import attach
from tte_acei_arb.ccw_secondary_imputation import mortality_pilot_group


def groups():
    rows, definition = expanded_fixture()
    attach(rows)
    from specification import input_domains

    return (
        mortality_pilot_group(rows, definition, "endpoint_D2_required"),
        mortality_pilot_group(rows, definition, "endpoint_C0_only"),
        input_domains(),
    )

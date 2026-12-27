from tte_acei_arb.ccw_analysis_features import _numeric_value

THRESHOLD = 5.0
GROUPS = ("potassium_d0_le_5_0", "potassium_d0_gt_5_0")
UNAVAILABLE = "potassium_d0_unassessable"


def potassium_group(row):
    maximum, _ = _numeric_value(row, "C0", "potassium")
    if maximum is None:
        return UNAVAILABLE
    return GROUPS[0] if maximum <= THRESHOLD else GROUPS[1]

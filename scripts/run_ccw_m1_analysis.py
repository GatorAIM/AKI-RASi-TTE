from tte_acei_arb.ccw_expanded_core_scope import EXPANDED_OUTCOMES
from tte_acei_arb.ccw_rebuilt_inventory import INVENTORY

HORIZONS = {
    name: ((90,) if name == "inpatient_rrt" else tuple(h for h in INVENTORY[name] if h <= 90))
    for name in EXPANDED_OUTCOMES
}

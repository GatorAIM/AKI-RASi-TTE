from .medication_audit import clean, missing


def modifier_category(value):
    if missing(value):
        return "missing"
    value = clean(value).upper()
    return (
        "equal"
        if value in {"EQ", "="}
        else "less_than"
        if value in {"LT", "LE", "<", "<="}
        else ("greater_than" if value in {"GT", "GE", ">", ">="} else "other")
    )

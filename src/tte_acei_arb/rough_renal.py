def _date(day):
    return f"(CASE WHEN {day} BETWEEN 1 AND 3652059 THEN DATE '0001-01-01' + ({day} - 1)::INTEGER END)"


def _age(day, birth):
    at, dob = _date(day), _date(birth)
    return (
        f"(date_part('year', {at}) - date_part('year', {dob}) - "
        f"CASE WHEN strftime({at}, '%m%d') < strftime({dob}, '%m%d') THEN 1 ELSE 0 END)::INTEGER"
    )


def _egfr(value, age, sex):
    ratio = f"({value} / CASE WHEN {sex} = 'F' THEN 0.7 ELSE 0.9 END)"
    return (
        f"CASE WHEN {age} BETWEEN 18 AND 110 AND {sex} IN ('M','F') "
        f"AND {value} > 0 AND isfinite({value}) THEN 142.0 * "
        f"pow(least({ratio}, 1.0), CASE WHEN {sex} = 'F' THEN -0.241 ELSE -0.302 END) * "
        f"pow(greatest({ratio}, 1.0), -1.2) * pow(0.9938, {age}) * "
        f"CASE WHEN {sex} = 'F' THEN 1.012 ELSE 1.0 END END"
    )

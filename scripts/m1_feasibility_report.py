MIN_CELL = 5


def check(ok):
    if not ok:
        raise ValueError("Invalid aggregate audit.")

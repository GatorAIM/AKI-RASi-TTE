from pathlib import Path

ERROR_TYPES = {
    "AuditInputError",
    "CCWJointImputationError",
    "CCWImputationError",
    "KeyError",
    "ValueError",
    "RuntimeError",
    "TypeError",
    "OverflowError",
    "FloatingPointError",
    "ZeroDivisionError",
    "LinAlgError",
    "IndexError",
    "MemoryError",
    "FileNotFoundError",
}
TARGETS = {
    "sbp0",
    "k0",
    "scr0",
    "sbp1",
    "k1",
    "scr1",
    "sbp_min_d0",
    "sbp_min_d1",
    "d0_hemoglobin_g_dl",
    "baseline_bmi_kg_m2",
    "d0_sodium",
}


def exceptions(error):
    seen = set()
    chain = []
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        chain.append(error)
        error = error.__cause__ if error.__cause__ is not None else error.__context__
    return reversed(chain)


def failure_path(error, root):
    frames_allowed = {root.resolve() / "src" / "tte_acei_arb", root.resolve() / "scripts"}
    path = []
    for exc in exceptions(error):
        frames = []
        tb = exc.__traceback__
        while tb is not None:
            source = Path(tb.tb_frame.f_code.co_filename).resolve()
            if source.parent in frames_allowed:
                frames.append({"file": source.name, "line": tb.tb_lineno})
            tb = tb.tb_next
        name = type(exc).__name__
        path.append({"type": name if name in ERROR_TYPES else "other_exception", "frames": frames})
    return path

from typing import NamedTuple
from .prior_medication_inputs import _unreadable
from .rough_inputs import seconds


class _Discharge(NamedTuple):
    minute: int | None
    disposition: str
    status: str


def _reliable_second(value):
    return (None if _unreadable(value) else seconds(value)) or None

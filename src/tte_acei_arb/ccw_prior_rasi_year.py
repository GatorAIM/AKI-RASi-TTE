from .enrollment_safety import d0_iv_vasopressor_witness
from .enrollment_strategy import _reliable_second


class D0PressorObserver:
    """Apply the production D0 AMED witness on the same row stream as medication staging."""

    def __init__(self):
        self.keys = set()
        self.positions = None

    def bind(self, header):
        self.positions = tuple(
            header.index(name)
            for name in (
                "MASKED_SOURCE",
                "ENCOUNTERID",
                "MEDADMIN_START_TIME",
                "RAW_MEDADMIN_MED_NAME",
                "MEDADMIN_ROUTE",
            )
        )

    def observe(self, stay, row, day):
        if day != stay[5] or stay[0] in self.keys:
            return
        source, encounter, clock, name, route = (row[pos] for pos in self.positions)
        # The primary AMED scanner tests this witness before recording D1/D2
        # medication, duplicate record IDs, or any strategy classifications.
        if d0_iv_vasopressor_witness(
            stay,
            source=source,
            encounter=encounter,
            start_day=day,
            start_second=_reliable_second(clock),
            raw_name=name,
            route=route,
        ):
            self.keys.add(stay[0])

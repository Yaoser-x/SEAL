"""M3-v2 geometry fusion on the SEAL-v6 receiver."""

from dataclasses import dataclass

from .seal_v6 import SEALv6


class SEALv6_1(SEALv6):
    def __init__(self, **params):
        super().__init__(m3=True, **params)

    def __call__(self, tick, ego, own_history, views):
        accepted, audit = super().__call__(tick, ego, own_history, views)
        for view in views:
            audit[view.packet.source]["sensor_xy"] = view.packet.pose[:2]
        return accepted, audit


@dataclass(frozen=True)
class Geometry:
    fields: int
    yaw: bool
    trigger: str = "all"
    use_range: bool = False

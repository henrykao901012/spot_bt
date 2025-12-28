# spot_bt/state.py

from dataclasses import dataclass


@dataclass
class SpotState:
    cash_available: float
    cash_reserved: float
    asset_available: float
    asset_reserved: float

    def copy(self) -> "SpotState":
        # 明確、可預期的 shallow copy
        return SpotState(
            cash_available=self.cash_available,
            cash_reserved=self.cash_reserved,
            asset_available=self.asset_available,
            asset_reserved=self.asset_reserved,
        )

from dataclasses import dataclass
from typing import Optional, Literal

Side = Literal["buy", "sell"]
OrderType = Literal["market", "limit"]


@dataclass
class Order:
    type: OrderType
    side: Side
    qty: float
    price: Optional[float] = None
    order_id: Optional[str] = None


@dataclass
class Fill:
    side: Side
    qty: float
    price: float
    fee: float
    fee_rate: float
    liquidity: str

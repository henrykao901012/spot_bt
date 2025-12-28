# spot_bt/fee_model.py


class FeeModel:
    """
    Simple spot fee model.

    Assumptions:
    - fee is charged on notional (qty * price)
    - maker / taker distinction is handled by order type if needed
    """

    def __init__(
        self,
        maker: float = 0.0002,
        taker: float = 0.0004,
        discount: float = 0.0,
    ):
        self.maker = maker
        self.taker = taker
        self.discount = discount

    def compute(self, fill: dict) -> float:
        """
        Compute fee for a fill.

        fill must contain:
        - qty
        - price
        - side

        Returns:
            fee (float)
        """
        qty = fill["qty"]
        price = fill["price"]

        # spot: market orders treated as taker
        rate = self.taker

        fee = qty * price * rate
        if self.discount > 0:
            fee *= 1.0 - self.discount

        return fee

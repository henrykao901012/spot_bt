# spot_bt/fill_model.py
import math
import random


class FillModel:
    """
    Probabilistic / partial fill model for spot trading.
    """

    def __init__(
        self,
        notional_full_threshold: float,
        d_full: float = 0.3,
        alpha: float = 1.6,
        sigma: float = 0.4,
        deterministic: bool = False,
    ):
        self.notional_full_threshold = notional_full_threshold
        self.d_full = d_full
        self.alpha = alpha
        self.sigma = sigma
        self.deterministic = deterministic

    def execute(self, order, bar, state):
        """
        Decide whether and how much of an order gets filled.

        Returns:
            None
            or {
                "side": "buy" | "sell",
                "qty": float,
                "price": float,
            }
        """
        price = bar["c"]
        notional = order.qty * price

        # --- fill probability ---
        if notional >= self.notional_full_threshold:
            p_fill = 1.0
        else:
            d = notional / self.notional_full_threshold
            p_fill = min(1.0, self.d_full * (d**self.alpha))

        if not self.deterministic:
            if random.random() > p_fill:
                return None

        # --- partial fill ratio ---
        if not self.deterministic:
            fill_ratio = min(1.0, max(0.0, random.gauss(1.0, self.sigma)))
        else:
            fill_ratio = 1.0

        qty_filled = order.qty * fill_ratio
        if qty_filled <= 0:
            return None

        return {
            "side": order.side,
            "qty": qty_filled,
            "price": price,
        }

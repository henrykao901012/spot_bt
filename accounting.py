def reserve_on_place(order, state: dict, price: float, fee_model, liquidity: str):
    notional = order.qty * price
    fee = fee_model.compute_fee(notional, liquidity)

    if order.side == "buy":
        state["cash_available"] -= notional + fee
        state["cash_reserved"] += notional + fee
    else:
        state["asset_available"] -= order.qty
        state["asset_reserved"] += order.qty


def consume_on_fill(order, fill_qty, price, state: dict, fee_model, liquidity: str):
    notional = fill_qty * price
    fee = fee_model.compute_fee(notional, liquidity)

    if order.side == "buy":
        state["cash_reserved"] -= notional + fee
        state["asset_available"] += fill_qty
    else:
        state["asset_reserved"] -= fill_qty
        state["cash_available"] += notional - fee

    state["fees_paid"] += fee

    return fee


def update_avg_cost(state: dict, qty: float, price: float, side: str):
    if side == "buy":
        total_qty = state["asset_available"]
        if total_qty > 0:
            state["avg_cost"] = (
                state["avg_cost"] * (total_qty - qty) + price * qty
            ) / total_qty

from .order_types import Fill
from .accounting import reserve_on_place, consume_on_fill, update_avg_cost


def step_spot(*, state, bar, orders, fill_model, fee_model):
    fills = []

    for o in orders:
        px = bar["c"] if o.type == "market" else o.price
        liquidity = "taker" if o.type == "market" else "maker"
        reserve_on_place(o, state.__dict__, px, fee_model, liquidity)

    for o in orders:
        fill_qty = (
            fill_model.fill_market(o.qty)
            if o.type == "market"
            else fill_model.fill_limit(
                side=o.side,
                limit_price=o.price,
                bar_low=bar["l"],
                bar_high=bar["h"],
                bar_close=bar["c"],
                qty=o.qty,
            )
        )
        if fill_qty <= 0:
            continue

        px = bar["c"] if o.type == "market" else o.price
        liquidity = "taker" if o.type == "market" else "maker"

        fee = consume_on_fill(o, fill_qty, px, state.__dict__, fee_model, liquidity)
        update_avg_cost(state.__dict__, fill_qty, px, o.side)

        fills.append(
            Fill(
                side=o.side,
                qty=fill_qty,
                price=px,
                fee=fee,
                fee_rate=fee_model.fee_rate(liquidity),
                liquidity=liquidity,
            )
        )

    return fills

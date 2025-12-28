# spot_bt/runner.py
from typing import Callable, Dict, Any, List, Optional
import math
import copy

from order_types import Order
from state import SpotState


def _safe_fee(fee_model, fill: Dict[str, Any]) -> float:
    """Support different fee model interfaces."""
    if fee_model is None:
        return 0.0
    if hasattr(fee_model, "compute"):
        return float(fee_model.compute(fill))
    if hasattr(fee_model, "calc"):
        return float(fee_model.calc(fill))
    if callable(fee_model):
        return float(fee_model(fill))
    raise AttributeError("fee_model must have .compute(fill) or be callable")


def _safe_execute(fill_model, order: Order, bar: Dict[str, float], state: SpotState):
    """Support different fill model interfaces."""
    if fill_model is None:
        return None
    if hasattr(fill_model, "execute"):
        return fill_model.execute(order, bar, state)
    if hasattr(fill_model, "fill"):
        return fill_model.fill(order, bar, state)
    if callable(fill_model):
        return fill_model(order, bar, state)
    raise AttributeError(
        "fill_model must have .execute(order, bar, state) or be callable"
    )


def run_spot(
    *,
    bars: List[Dict[str, float]],
    initial_state: SpotState,
    get_orders: Callable[[int, Dict[str, float], SpotState], List[Order]],
    fill_model,
    fee_model,
    benchmark_close: Optional[List[float]] = None,
    bar_seconds: float = 300.0,
) -> Dict[str, Any]:
    """
    Core spot backtest runner.

    Responsibilities:
    - iterate bars
    - call strategy
    - execute fills (via FillModel.execute)
    - apply fees & accounting
    - record logs / fills
    - compute basic metrics

    NO plotting.
    NO file I/O.
    """

    if not bars:
        return {
            "logs": [],
            "fills": [],
            "metrics": {},
            "final_state": copy.deepcopy(initial_state),
        }

    # -------------------------------------------------
    # state copy (do not mutate user input)
    # -------------------------------------------------
    state: SpotState = copy.deepcopy(initial_state)

    logs: List[Dict[str, Any]] = []
    fills: List[Dict[str, Any]] = []

    equity_start = float(state.cash_available)

    fee_cum = 0.0

    # -------------------------------------------------
    # main loop
    # -------------------------------------------------
    for i, bar in enumerate(bars):
        ts = bar["ts"]
        close = float(bar["c"])

        # -----------------------------
        # strategy
        # -----------------------------
        orders = get_orders(i, bar, state) or []

        fee_bar = 0.0

        # -----------------------------
        # execution
        # -----------------------------
        for order in orders:
            fill = _safe_execute(fill_model, order, bar, state)
            if fill is None:
                continue

            side = str(fill["side"]).lower()
            qty = float(fill["qty"])
            price = float(fill["price"])

            if qty <= 0 or price <= 0:
                continue

            fee = _safe_fee(fee_model, fill)
            if not math.isfinite(fee) or fee < 0:
                fee = 0.0

            # Safety guards (should rarely trigger if fill_model is correct)
            if side == "buy":
                cost = qty * price + fee
                if cost > state.cash_available + 1e-12:
                    continue  # cannot afford
                state.cash_available -= cost
                state.asset_available += qty

            elif side == "sell":
                if qty > state.asset_available + 1e-12:
                    continue  # cannot sell more than you have
                proceeds = qty * price - fee
                state.cash_available += proceeds
                state.asset_available -= qty
            else:
                continue

            fee_bar += fee
            fee_cum += fee

            fills.append(
                {
                    "ts": ts,
                    "side": side,
                    "qty": qty,
                    "price": price,
                    "fee": fee,
                }
            )

        # -----------------------------
        # logging
        # -----------------------------
        equity = float(state.cash_available + state.asset_available * close)
        exposure = 0.0
        if equity > 0:
            exposure = abs(float(state.asset_available) * close) / equity
            exposure = max(0.0, min(1.0, exposure))

        logs.append(
            {
                "ts": ts,
                "close": close,
                "cash": float(state.cash_available),
                "asset": float(state.asset_available),
                "equity": equity,
                "fee": float(fee_bar),
                "fees_cum": float(fee_cum),
                "exposure": float(exposure),
            }
        )

    # -------------------------------------------------
    # metrics (basic but clean)
    # -------------------------------------------------
    equity_end = float(logs[-1]["equity"])

    # returns
    rets: List[float] = []
    for j in range(1, len(logs)):
        prev = float(logs[j - 1]["equity"])
        curr = float(logs[j]["equity"])
        if prev > 0:
            rets.append(curr / prev - 1.0)

    mean_r = sum(rets) / len(rets) if rets else 0.0
    var_r = sum((r - mean_r) ** 2 for r in rets) / len(rets) if rets else 0.0
    std_r = math.sqrt(var_r) if var_r > 0 else 0.0

    ann_factor = math.sqrt(365.0 * 24.0 * 60.0 * 60.0 / float(bar_seconds))
    vol_ann = std_r * ann_factor
    sharpe = (mean_r / std_r * ann_factor) if std_r > 0 else 0.0

    # drawdown
    eq_curve = [float(x["equity"]) for x in logs]
    run_max = -1e300
    max_dd = 0.0
    dd_dur = 0
    cur_dur = 0
    for v in eq_curve:
        if v > run_max:
            run_max = v
            cur_dur = 0
        else:
            cur_dur += 1
            dd = (v / run_max - 1.0) if run_max > 0 else 0.0
            if dd < max_dd:
                max_dd = dd
            if cur_dur > dd_dur:
                dd_dur = cur_dur

    # benchmark
    bench_ret_pct = None
    if benchmark_close is not None and len(benchmark_close) >= 2:
        b0 = float(benchmark_close[0])
        b1 = (
            float(benchmark_close[len(eq_curve) - 1])
            if len(benchmark_close) >= len(eq_curve)
            else float(benchmark_close[-1])
        )
        if b0 != 0:
            bench_ret_pct = (b1 / b0 - 1.0) * 100.0

    # trade count: count sells as "closed trade" (simple)
    total_trades = sum(1 for f in fills if f["side"] == "sell")

    metrics: Dict[str, Any] = {
        "Start Value": equity_start,
        "End Value": equity_end,
        "Total Return [%]": (
            (equity_end / equity_start - 1.0) * 100.0 if equity_start > 0 else 0.0
        ),
        "Benchmark Return [%]": bench_ret_pct,
        "Volatility (ann.)": vol_ann,
        "Sharpe Ratio": sharpe,
        "Max Drawdown [%]": max_dd * 100.0,
        "Max Drawdown Duration": dd_dur,
        "Total Trades": total_trades,
        "Total Fees Paid": float(fee_cum),
    }

    return {
        "logs": logs,
        "fills": fills,
        "metrics": metrics,
        "final_state": state,
    }

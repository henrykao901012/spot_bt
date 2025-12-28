import numpy as np


def compute_metrics(
    *,
    logs,
    fills,
    benchmark_close=None,
    bar_seconds: float = 300.0,
):
    """
    Compute spot backtest metrics from logs & fills only.

    logs: list of dicts
        required keys: equity, close

    fills: list of dicts
        required keys: side, qty, price, fee, i
    """

    metrics = {}

    # -------------------------------------------------
    # Equity series
    # -------------------------------------------------
    equity = np.array([l["equity"] for l in logs], dtype=float)
    close = np.array([l["close"] for l in logs], dtype=float)

    start_val = equity[0]
    end_val = equity[-1]

    metrics["Start Value"] = start_val
    metrics["End Value"] = end_val

    ret = (end_val / start_val) - 1.0
    metrics["Total Return [%]"] = ret * 100.0

    # -------------------------------------------------
    # Returns
    # -------------------------------------------------
    rets = np.diff(equity) / equity[:-1]
    rets = rets[np.isfinite(rets)]

    if len(rets) > 1:
        vol = np.std(rets) * np.sqrt(365 * 24 * 3600 / bar_seconds)
        sharpe = (
            np.mean(rets)
            / (np.std(rets) + 1e-12)
            * np.sqrt(365 * 24 * 3600 / bar_seconds)
        )
    else:
        vol = 0.0
        sharpe = 0.0

    metrics["Volatility (ann.)"] = vol
    metrics["Sharpe Ratio"] = sharpe

    # Sortino
    downside = rets[rets < 0]
    if len(downside) > 0:
        sortino = (
            np.mean(rets)
            / (np.std(downside) + 1e-12)
            * np.sqrt(365 * 24 * 3600 / bar_seconds)
        )
    else:
        sortino = np.nan
    metrics["Sortino Ratio"] = sortino

    # -------------------------------------------------
    # Drawdown
    # -------------------------------------------------
    peak = np.maximum.accumulate(equity)
    dd = equity / peak - 1.0
    max_dd = dd.min()

    metrics["Max Drawdown [%]"] = max_dd * 100.0

    # drawdown duration
    dd_dur = 0
    max_dd_dur = 0
    for x in dd:
        if x < 0:
            dd_dur += 1
            max_dd_dur = max(max_dd_dur, dd_dur)
        else:
            dd_dur = 0

    metrics["Max Drawdown Duration"] = max_dd_dur

    # CAGR & Calmar
    total_years = len(logs) * bar_seconds / (365 * 24 * 3600)
    if total_years > 0:
        cagr = (end_val / start_val) ** (1 / total_years) - 1.0
    else:
        cagr = 0.0

    metrics["CAGR [%]"] = cagr * 100.0
    metrics["Calmar Ratio"] = cagr / abs(max_dd) if max_dd < 0 else np.nan

    # -------------------------------------------------
    # Trade reconstruction (simple FIFO)
    # -------------------------------------------------
    trades = []
    pos_qty = 0.0
    pos_cost = 0.0
    pos_start_i = None

    for f in fills:
        side = f["side"]
        qty = f["qty"]
        price = f["price"]
        fee = f["fee"]
        i = f["i"]

        if side == "buy":
            if pos_qty == 0:
                pos_start_i = i
            pos_cost += qty * price + fee
            pos_qty += qty

        elif side == "sell" and pos_qty > 0:
            sell_qty = min(qty, pos_qty)
            pnl = sell_qty * price - sell_qty / pos_qty * pos_cost - fee
            ret_pct = pnl / (sell_qty / pos_qty * pos_cost)

            trades.append(
                {
                    "pnl": pnl,
                    "ret": ret_pct,
                    "duration": i - pos_start_i if pos_start_i is not None else 0,
                }
            )

            pos_qty -= sell_qty
            pos_cost *= pos_qty / (pos_qty + sell_qty) if pos_qty > 0 else 0.0
            if pos_qty == 0:
                pos_start_i = None

    # -------------------------------------------------
    # Trade metrics
    # -------------------------------------------------
    metrics["Total Trades"] = len(trades)
    metrics["Closed Trades"] = len(trades)
    metrics["Open Trades"] = 1 if pos_qty > 0 else 0

    if trades:
        rets_t = np.array([t["ret"] for t in trades])
        pnls = np.array([t["pnl"] for t in trades])
        durs = np.array([t["duration"] for t in trades])

        wins = rets_t > 0
        losses = rets_t < 0

        metrics["Win Rate [%]"] = wins.mean() * 100.0
        metrics["Best Trade [%]"] = rets_t.max() * 100.0
        metrics["Worst Trade [%]"] = rets_t.min() * 100.0
        metrics["Avg Trade [%]"] = rets_t.mean() * 100.0

        metrics["Avg Winning Trade [%]"] = (
            rets_t[wins].mean() * 100.0 if wins.any() else 0.0
        )
        metrics["Avg Losing Trade [%]"] = (
            rets_t[losses].mean() * 100.0 if losses.any() else 0.0
        )

        gross_win = pnls[pnls > 0].sum()
        gross_loss = -pnls[pnls < 0].sum()
        metrics["Profit Factor"] = gross_win / gross_loss if gross_loss > 0 else np.inf

        metrics["Expectancy"] = pnls.mean()
        metrics["Avg Trade Duration"] = durs.mean()

    else:
        metrics["Win Rate [%]"] = 0.0
        metrics["Profit Factor"] = 0.0
        metrics["Expectancy"] = 0.0

    # -------------------------------------------------
    # Fees
    # -------------------------------------------------
    total_fees = sum(f["fee"] for f in fills)
    metrics["Total Fees Paid"] = total_fees
    metrics["Avg Fee per Trade"] = total_fees / len(trades) if trades else 0.0

    return metrics

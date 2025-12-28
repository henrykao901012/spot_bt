from datetime import timedelta
import numpy as np


def _fmt(v, pct=False, digits=4):
    if v is None:
        return "N/A"
    if isinstance(v, (float, np.floating)):
        if pct:
            return f"{v:.{digits}f}"
        return f"{v:.{digits}f}"
    return str(v)


def print_spot_report(
    *,
    metrics: dict,
    start_ts=None,
    end_ts=None,
    bar_seconds: float = 300.0,
):
    """
    Pretty-print spot backtest metrics.

    metrics: output of compute_metrics()
    """

    def line():
        print("-" * 56)

    print("\n================= SPOT BACKTEST SUMMARY =================\n")

    # -------------------------------------------------
    # Period
    # -------------------------------------------------
    print("Period")
    line()

    if start_ts and end_ts:
        duration = timedelta(seconds=(end_ts - start_ts))
        print(f"{'Start':<28} {start_ts}")
        print(f"{'End':<28} {end_ts}")
        print(f"{'Duration':<28} {duration}")
    else:
        print(f"{'Bars':<28} {metrics.get('Max Drawdown Duration', 'N/A')}")

    print()

    # -------------------------------------------------
    # Equity
    # -------------------------------------------------
    print("Equity")
    line()

    print(f"{'Start Value':<28} {_fmt(metrics.get('Start Value'))}")
    print(f"{'End Value':<28} {_fmt(metrics.get('End Value'))}")
    print(f"{'Total Return [%]':<28} {_fmt(metrics.get('Total Return [%]'))}")
    print(f"{'CAGR [%]':<28} {_fmt(metrics.get('CAGR [%]'))}")
    print(f"{'Volatility (ann.)':<28} {_fmt(metrics.get('Volatility (ann.)'))}")
    print(f"{'Sharpe Ratio':<28} {_fmt(metrics.get('Sharpe Ratio'))}")
    print(f"{'Sortino Ratio':<28} {_fmt(metrics.get('Sortino Ratio'))}")
    print(f"{'Calmar Ratio':<28} {_fmt(metrics.get('Calmar Ratio'))}")

    print()

    # -------------------------------------------------
    # Risk
    # -------------------------------------------------
    print("Risk")
    line()

    print(f"{'Max Drawdown [%]':<28} {_fmt(metrics.get('Max Drawdown [%]'))}")
    print(
        f"{'Max Drawdown Duration':<28} {metrics.get('Max Drawdown Duration', 'N/A')} bars"
    )

    print()

    # -------------------------------------------------
    # Trades
    # -------------------------------------------------
    print("Trades")
    line()

    print(f"{'Total Trades':<28} {metrics.get('Total Trades')}")
    print(f"{'Closed Trades':<28} {metrics.get('Closed Trades')}")
    print(f"{'Open Trades':<28} {metrics.get('Open Trades')}")
    print(f"{'Win Rate [%]':<28} {_fmt(metrics.get('Win Rate [%]'))}")
    print(f"{'Best Trade [%]':<28} {_fmt(metrics.get('Best Trade [%]'))}")
    print(f"{'Worst Trade [%]':<28} {_fmt(metrics.get('Worst Trade [%]'))}")
    print(f"{'Avg Trade [%]':<28} {_fmt(metrics.get('Avg Trade [%]'))}")
    print(f"{'Avg Winning Trade [%]':<28} {_fmt(metrics.get('Avg Winning Trade [%]'))}")
    print(f"{'Avg Losing Trade [%]':<28} {_fmt(metrics.get('Avg Losing Trade [%]'))}")
    print(f"{'Avg Trade Duration':<28} {_fmt(metrics.get('Avg Trade Duration'))} bars")
    print(f"{'Profit Factor':<28} {_fmt(metrics.get('Profit Factor'))}")
    print(f"{'Expectancy':<28} {_fmt(metrics.get('Expectancy'))}")

    print()

    # -------------------------------------------------
    # Execution
    # -------------------------------------------------
    print("Execution")
    line()

    print(f"{'Total Fees Paid':<28} {_fmt(metrics.get('Total Fees Paid'))}")
    print(f"{'Avg Fee per Trade':<28} {_fmt(metrics.get('Avg Fee per Trade'))}")

    print("\n========================================================\n")

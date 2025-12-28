# plot.py
# ------------------------------------------------------------
# vectorbt-like plotting (Plotly) for spot_bt
# - 3 rows: Cumulative Returns (Value + Benchmark + Drawdown),
#          Orders (Close + Buy/Sell),
#          Trade PnL (Closed Profit/Loss with size by |PnL|)
# - Can show inline in notebook
# - Can export to JPG/PNG via kaleido (NO HTML)
# ------------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union, Any, Dict, Iterable, List

import numpy as np
import pandas as pd

import plotly.graph_objects as go
from plotly.subplots import make_subplots


_COL = {
    "blue": "#1f77b4",
    "red": "#d62728",
    "green": "#2ca02c",
    "purple": "#9467bd",
    "gray": "#7f7f7f",
    "orange": "#ff7f0e",
}


def _ensure_series(x: Any, name: str) -> pd.Series:
    if isinstance(x, pd.Series):
        s = x.copy()
        if s.name is None:
            s.name = name
        return s
    if isinstance(x, (list, tuple, np.ndarray)):
        return pd.Series(x, name=name)
    if isinstance(x, pd.DataFrame) and x.shape[1] == 1:
        s = x.iloc[:, 0].copy()
        s.name = name
        return s
    raise TypeError(f"{name} must be pd.Series (got {type(x)})")


def _ensure_df(x: Any) -> pd.DataFrame:
    if x is None:
        return pd.DataFrame()
    if isinstance(x, pd.DataFrame):
        return x.copy()
    if isinstance(x, (list, tuple)):
        return pd.DataFrame(list(x))
    raise TypeError(f"fills/trades must be pd.DataFrame or list[dict] (got {type(x)})")


def _to_dt_index(values: Any) -> pd.DatetimeIndex:
    """Accept datetime-like, epoch seconds/ms/us/ns; return DatetimeIndex."""
    if isinstance(values, pd.DatetimeIndex):
        return values
    s = pd.Series(values)
    if np.issubdtype(s.dtype, np.datetime64):
        return pd.to_datetime(s)
    x = pd.to_numeric(s, errors="coerce")
    x = x.dropna()
    if len(x) == 0:
        # fallback (may be already datetime strings)
        return pd.to_datetime(pd.Series(values), errors="coerce")

    m = float(np.nanmedian(x.values))
    # Heuristics
    if m > 1e17:  # ns
        return pd.to_datetime(pd.Series(values), unit="ns", errors="coerce")
    if m > 1e14:  # us
        return pd.to_datetime(pd.Series(values), unit="us", errors="coerce")
    if m > 1e11:  # ms
        return pd.to_datetime(pd.Series(values), unit="ms", errors="coerce")
    # seconds
    return pd.to_datetime(pd.Series(values), unit="s", errors="coerce")


def _cum_factor_from_equity(equity: pd.Series) -> pd.Series:
    eq = equity.astype(float).copy()
    base = float(eq.iloc[0]) if len(eq) else 1.0
    if base == 0:
        base = 1.0
    return (eq / base).rename("Value")


def _bench_factor(benchmark_close: pd.Series) -> pd.Series:
    b = benchmark_close.astype(float).copy()
    base = float(b.iloc[0]) if len(b) else 1.0
    if base == 0:
        base = 1.0
    return (b / base).rename("Benchmark")


def _dd_from_equity(equity: pd.Series) -> pd.Series:
    eq = equity.astype(float)
    peak = eq.cummax()
    dd = (eq / peak) - 1.0
    return dd.rename("Drawdown")


def _safe_write_image(fig: go.Figure, path: Union[str, Path]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Requires: pip install -U kaleido
    fig.write_image(str(path), scale=2)


def _pick_col(df: pd.DataFrame, names: Iterable[str]) -> Optional[str]:
    for n in names:
        if n in df.columns:
            return n
    return None


def _build_trades_from_fills(fills: pd.DataFrame) -> pd.DataFrame:
    """
    Minimal closed-trade reconstruction:
    Pair buy->sell sequentially (spot long-only by default).
    Requires fills with columns: side, qty, price (or fill_price/px), ts (or datetime index).
    Output columns:
      entry_time, exit_time, entry_price, exit_price, qty, pnl_pct
    """
    if fills is None or len(fills) == 0:
        return pd.DataFrame(
            columns=["entry_time", "exit_time", "side", "qty", "pnl_pct", "duration"]
        )

    f = fills.copy()
    if "ts" in f.columns:
        f["ts"] = _to_dt_index(f["ts"].values)
        f = f.set_index("ts")
    elif not isinstance(f.index, pd.DatetimeIndex):
        f.index = _to_dt_index(f.index)

    f = f.sort_index()

    side_col = _pick_col(f, ["side"])
    px_col = _pick_col(f, ["price", "fill_price", "px"])
    qty_col = _pick_col(f, ["qty", "quantity", "filled_qty", "filled"])
    if side_col is None or px_col is None or qty_col is None:
        return pd.DataFrame(
            columns=["entry_time", "exit_time", "side", "qty", "pnl_pct", "duration"]
        )

    side = f[side_col].astype(str).str.lower()
    px = pd.to_numeric(f[px_col], errors="coerce").astype(float)
    qty = pd.to_numeric(f[qty_col], errors="coerce").astype(float)

    # Long-only pairing: buy opens, sell closes.
    open_stack: List[Dict[str, Any]] = []
    trades: List[Dict[str, Any]] = []
    for ts, s, p, q in zip(f.index, side.values, px.values, qty.values):
        if not np.isfinite(p) or not np.isfinite(q) or q <= 0:
            continue
        if s == "buy":
            open_stack.append({"ts": ts, "px": p, "qty": q})
        elif s == "sell":
            rem = q
            while rem > 0 and open_stack:
                lot = open_stack[0]
                lot_qty = lot["qty"]
                take = min(rem, lot_qty)
                entry_ts = lot["ts"]
                entry_px = lot["px"]
                exit_ts = ts
                exit_px = p
                pnl_pct = (exit_px / entry_px - 1.0) * 100.0
                trades.append(
                    dict(
                        entry_time=entry_ts,
                        exit_time=exit_ts,
                        side="buy",
                        qty=take,
                        entry_price=entry_px,
                        exit_price=exit_px,
                        pnl_pct=pnl_pct,
                    )
                )
                lot["qty"] -= take
                rem -= take
                if lot["qty"] <= 1e-12:
                    open_stack.pop(0)

    if not trades:
        return pd.DataFrame(
            columns=["entry_time", "exit_time", "side", "qty", "pnl_pct", "duration"]
        )

    t = pd.DataFrame(trades)
    t["entry_time"] = pd.to_datetime(t["entry_time"])
    t["exit_time"] = pd.to_datetime(t["exit_time"])
    # duration in bars is unknown here; keep a proxy in days (or 1)
    dur = (t["exit_time"] - t["entry_time"]).dt.total_seconds()
    t["duration"] = dur.fillna(0.0)
    return t


def plot_vectorbt_like(
    *,
    price: pd.Series,
    equity: pd.Series,
    fills: pd.DataFrame,
    benchmark_close: Optional[pd.Series] = None,
    out_dir: Optional[Union[str, Path]] = None,
    filename: str = "portfolio.jpg",
    show: bool = True,
    height: int = 900,
    width: int = 650,
) -> go.Figure:
    price = _ensure_series(price, "price")
    equity = _ensure_series(equity, "equity")
    fills = _ensure_df(fills)

    # -----------------------
    # ensure datetime index
    # -----------------------
    if not isinstance(price.index, pd.DatetimeIndex):
        price.index = _to_dt_index(price.index)
    if not isinstance(equity.index, pd.DatetimeIndex):
        equity.index = _to_dt_index(equity.index)

    # normalize fills time index
    if len(fills) > 0:
        f = fills.copy()
        if "ts" in f.columns:
            f["ts"] = _to_dt_index(f["ts"].values)
            f = f.set_index("ts")
        elif not isinstance(f.index, pd.DatetimeIndex):
            f.index = _to_dt_index(f.index)
        fills = f.sort_index()

    # align to common timeline
    common = price.index.intersection(equity.index)
    price = price.loc[common]
    equity = equity.loc[common]

    # -----------------------
    # factors
    # -----------------------
    bench_factor = None
    if benchmark_close is not None:
        benchmark_close = _ensure_series(benchmark_close, "benchmark")
        if not isinstance(benchmark_close.index, pd.DatetimeIndex):
            benchmark_close.index = _to_dt_index(benchmark_close.index)
        benchmark_close = benchmark_close.reindex(common).ffill().bfill()
        bench_factor = _bench_factor(benchmark_close)

    value_factor = _cum_factor_from_equity(equity)

    dd = _dd_from_equity(equity)  # dd <= 0
    dd_floor = (1.0 + dd).rename("DrawdownFloor")  # <= 1.0

    # Close factor (price normalized to 1.0 at start)
    p0 = float(price.iloc[0]) if len(price) else 1.0
    if not np.isfinite(p0) or p0 == 0:
        p0 = 1.0
    close_factor = (
        (price.astype(float) / p0).replace([np.inf, -np.inf], np.nan).ffill().bfill()
    )

    # trades + buy/sell markers from fills
    trades = _build_trades_from_fills(fills)

    buys = pd.DataFrame()
    sells = pd.DataFrame()
    if len(fills) > 0 and "side" in fills.columns:
        side = fills["side"].astype(str).str.lower()
        buys = fills[side == "buy"]
        sells = fills[side == "sell"]

    def _marker_y(df_side: pd.DataFrame) -> np.ndarray:
        c = _pick_col(df_side, ["price", "fill_price", "px"])
        if c is not None:
            return pd.to_numeric(df_side[c], errors="coerce").astype(float).values
        return price.reindex(df_side.index).astype(float).values

    # -----------------------
    # subplot layout
    # -----------------------
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.30, 0.45, 0.25],
        subplot_titles=("Cumulative Returns", "Orders", "Trade PnL"),
        specs=[
            [{"secondary_y": True}],  # row1: allow benchmark on secondary y
            [{"secondary_y": False}],
            [{"secondary_y": False}],
        ],
    )

    # -----------------------
    # Row 1: cumulative returns + drawdown (vectorbt style)
    # include: Benchmark (secondary y), Value, Close (VISUAL scaled), Drawdown shading to baseline=1
    # -----------------------

    # Close factor (price normalized to 1.0 at start)
    p0 = float(price.iloc[0]) if len(price) else 1.0
    if not np.isfinite(p0) or p0 == 0:
        p0 = 1.0
    close_factor = (
        (price.astype(float) / p0).replace([np.inf, -np.inf], np.nan).ffill().bfill()
    )

    # --- VISUAL SCALE: compress/expand close to value amplitude (shape preserved) ---
    vmin, vmax = np.nanmin(value_factor.values), np.nanmax(value_factor.values)
    cmin, cmax = np.nanmin(close_factor.values), np.nanmax(close_factor.values)

    v_span = max(1e-12, vmax - vmin)
    c_span = max(1e-12, cmax - cmin)

    k = v_span / c_span
    close_vis = (
        1.0 + (close_factor - 1.0) * k
    )  # ✅ shape preserved, amplitude matched to Value

    # ✅ Benchmark on secondary_y to avoid squashing
    if bench_factor is not None:
        fig.add_trace(
            go.Scatter(
                x=bench_factor.index,
                y=bench_factor.values,
                mode="lines",
                name="Benchmark",
                line=dict(color=_COL["gray"], width=2),
            ),
            row=1,
            col=1,
            secondary_y=True,
        )

    # Value
    fig.add_trace(
        go.Scatter(
            x=value_factor.index,
            y=value_factor.values,
            mode="lines",
            name="Value",
            line=dict(color=_COL["purple"], width=2),
        ),
        row=1,
        col=1,
        secondary_y=False,
    )

    # Close (VISUAL scaled)
    fig.add_trace(
        go.Scatter(
            x=close_vis.index,
            y=close_vis.values,
            mode="lines",
            name="Close",
            line=dict(color=_COL["blue"], width=2),
        ),
        row=1,
        col=1,
        secondary_y=False,
    )

    # baseline at 1.0 (must be right before Drawdown for fill=tonexty)
    fig.add_trace(
        go.Scatter(
            x=value_factor.index,
            y=np.ones_like(value_factor.values),
            mode="lines",
            line=dict(color=_COL["gray"], width=1, dash="dash"),
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
        secondary_y=False,
    )

    # Drawdown shading: fill between dd_floor and baseline=1
    fig.add_trace(
        go.Scatter(
            x=dd_floor.index,
            y=dd_floor.values,
            mode="lines",
            name="Drawdown",
            line=dict(color=_COL["red"], width=1),
            fill="tonexty",
            fillcolor="rgba(214, 39, 40, 0.30)",
            hovertemplate="Drawdown: %{customdata:.2%}<extra></extra>",
            customdata=dd.values,
        ),
        row=1,
        col=1,
        secondary_y=False,
    )

    # ✅ Primary y-range uses Value + Close_vis + baseline + drawdown_floor
    y_primary = pd.concat([value_factor, close_vis, dd_floor], axis=0).astype(float)
    ymin = float(np.nanmin(y_primary.values))
    ymax = float(np.nanmax(y_primary.values))
    ymin = min(ymin, 1.0)
    ymax = max(ymax, 1.0)
    pad = max(1e-6, 0.06 * (ymax - ymin))
    fig.update_yaxes(
        title_text="Cumulative returns",
        row=1,
        col=1,
        secondary_y=False,
        range=[ymin - pad, ymax + pad],
    )

    # secondary y (benchmark): hide ticks like vectorbt
    fig.update_yaxes(
        row=1,
        col=1,
        secondary_y=True,
        showgrid=False,
        showticklabels=False,
        title_text="",
    )

    # ============================================================
    # Row 2: Orders (Price + buy/sell markers)
    # ============================================================
    fig.add_trace(
        go.Scatter(
            x=price.index,
            y=price.values,
            mode="lines",
            name="Close",
            showlegend=False,  # Close already shown in row1 legend
            line=dict(color=_COL["blue"], width=2),
        ),
        row=2,
        col=1,
    )

    if len(buys) > 0:
        fig.add_trace(
            go.Scatter(
                x=buys.index,
                y=_marker_y(buys),
                mode="markers",
                name="Buy",
                marker=dict(symbol="triangle-up", size=10, color=_COL["green"]),
            ),
            row=2,
            col=1,
        )

    if len(sells) > 0:
        fig.add_trace(
            go.Scatter(
                x=sells.index,
                y=_marker_y(sells),
                mode="markers",
                name="Sell",
                marker=dict(symbol="triangle-down", size=10, color=_COL["red"]),
            ),
            row=2,
            col=1,
        )

    fig.update_yaxes(title_text="Price", row=2, col=1)

    # ============================================================
    # Row 3: Trade PnL (red/green, size by |PnL|)
    # ============================================================
    if len(trades) > 0 and "pnl_pct" in trades.columns:
        t = trades.copy()

        # robust datetime
        if "exit_time" in t.columns:
            t["exit_time"] = pd.to_datetime(t["exit_time"], errors="coerce")
        else:
            # if your trades builder uses index etc
            t["exit_time"] = pd.to_datetime(t.index, errors="coerce")

        pnl = pd.to_numeric(t["pnl_pct"], errors="coerce").astype(float)
        abs_pnl = np.abs(pnl.values)

        # vectorbt-like marker sizing (robust scaling with percentiles)
        if np.isfinite(abs_pnl).any():
            p10 = float(np.nanpercentile(abs_pnl, 10))
            p90 = float(np.nanpercentile(abs_pnl, 90))
            denom = (p90 - p10) if (p90 - p10) > 1e-12 else 1.0
            sizes = 6.0 + 14.0 * np.clip((abs_pnl - p10) / denom, 0.0, 1.0)
        else:
            sizes = np.full_like(abs_pnl, 8.0, dtype=float)

        prof = t[pnl > 0].copy()
        loss = t[pnl <= 0].copy()

        if len(prof) > 0:
            fig.add_trace(
                go.Scatter(
                    x=prof["exit_time"],
                    y=prof["pnl_pct"],
                    mode="markers",
                    name="Closed - Profit",
                    marker=dict(
                        color=_COL["green"], size=sizes[pnl > 0], symbol="circle"
                    ),
                ),
                row=3,
                col=1,
            )

        if len(loss) > 0:
            fig.add_trace(
                go.Scatter(
                    x=loss["exit_time"],
                    y=loss["pnl_pct"],
                    mode="markers",
                    name="Closed - Loss",
                    marker=dict(
                        color=_COL["red"], size=sizes[pnl <= 0], symbol="circle"
                    ),
                ),
                row=3,
                col=1,
            )

    # dashed zero line (SAFE: only row=3, won't break row=2)
    fig.add_hline(
        y=0,
        line=dict(color=_COL["gray"], width=1, dash="dash"),
        row=3,
        col=1,
    )

    fig.update_yaxes(title_text="Trade PnL", row=3, col=1)

    # -----------------------
    # vectorbt-like layout
    # -----------------------
    fig.update_layout(
        template="plotly",
        height=height,
        width=width,
        margin=dict(l=60, r=25, t=60, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
        ),
        hovermode="x unified",
    )

    # center subplot titles
    for ann in fig.layout.annotations:
        ann.font = dict(size=14)
        ann.x = 0.5
        ann.xanchor = "center"

    # export to JPG/PNG (NO HTML)
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        _safe_write_image(fig, out_dir / filename)

    if show:
        fig.show()

    return fig


def plot_spot_diagnostics(
    *,
    equity: pd.Series,
    fees: pd.Series,
    exposure: pd.Series,
    trades: pd.DataFrame,
    out_dir: Optional[Union[str, Path]] = None,
    filename: str = "diagnostics.jpg",
    show: bool = True,
    height: int = 800,
    width: int = 650,
) -> go.Figure:
    equity = _ensure_series(equity, "equity")
    fees = _ensure_series(fees, "fees").reindex(equity.index).fillna(0.0)
    exposure = (
        _ensure_series(exposure, "exposure").reindex(equity.index).ffill().fillna(0.0)
    )
    trades = _ensure_df(trades)

    cum_fees = fees.cumsum()

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.34, 0.33, 0.33],
        subplot_titles=("Cumulative Fees", "Exposure", "Trade PnL Distribution"),
    )

    # Row 1: cumulative fees
    fig.add_trace(
        go.Scatter(
            x=cum_fees.index,
            y=cum_fees.values,
            mode="lines",
            name="Fees",
            line=dict(color=_COL["orange"], width=2),
        ),
        row=1,
        col=1,
    )
    fig.update_yaxes(title_text="Fees", row=1, col=1)

    # Row 2: exposure (0~1 或 0~100% 都可；這裡假設你傳 0~1)
    fig.add_trace(
        go.Scatter(
            x=exposure.index,
            y=(exposure.values * 100.0),
            mode="lines",
            name="Exposure",
            line=dict(color=_COL["blue"], width=2),
        ),
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text="Exposure %", row=2, col=1)

    # Row 3: trade pnl histogram
    if len(trades) > 0 and "pnl_pct" in trades.columns:
        pnl = pd.to_numeric(trades["pnl_pct"], errors="coerce").dropna().astype(float)
        fig.add_trace(
            go.Histogram(
                x=pnl.values,
                nbinsx=30,
                name="PnL",
                marker=dict(color=_COL["blue"]),
                opacity=0.85,
            ),
            row=3,
            col=1,
        )
    fig.update_yaxes(title_text="Count", row=3, col=1)
    fig.update_xaxes(title_text="PnL %", row=3, col=1)

    fig.update_layout(
        template="plotly",
        height=height,
        width=width,
        margin=dict(l=60, r=25, t=60, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        hovermode="x unified",
    )

    for ann in fig.layout.annotations:
        ann.font = dict(size=14)
        ann.x = 0.5
        ann.xanchor = "center"

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        _safe_write_image(fig, out_dir / filename)

    if show:
        fig.show()

    return fig


def plot_all(
    *,
    price: pd.Series,
    equity: pd.Series,
    fills: pd.DataFrame,
    benchmark_close: Optional[pd.Series] = None,
    fees: Optional[pd.Series] = None,
    exposure: Optional[pd.Series] = None,
    out_dir: Optional[Union[str, Path]] = None,
    show: bool = True,
    main_filename: str = "portfolio.jpg",
    diag_filename: str = "diagnostics.jpg",
    height: int = 900,
    width: int = 650,
) -> Dict[str, Any]:
    price = _ensure_series(price, "price")
    equity = _ensure_series(equity, "equity")
    fills = _ensure_df(fills)

    # trades from fills (用你現有那個 helper)
    trades = _build_trades_from_fills(fills)

    # fees：沒給就從 fills 裡撈（找不到就 0）
    if fees is None:
        f = fills.copy()
        if "ts" in f.columns:
            f["ts"] = _to_dt_index(f["ts"].values)
            f = f.set_index("ts")
        if not isinstance(f.index, pd.DatetimeIndex):
            f.index = _to_dt_index(f.index)

        fee_col = _pick_col(f, ["fee", "fee_quote", "fee_paid", "fee_amount"])
        if fee_col is None:
            fees = pd.Series(0.0, index=equity.index, name="fees")
        else:
            tmp = pd.to_numeric(f[fee_col], errors="coerce").fillna(0.0)
            fees = tmp.reindex(equity.index).fillna(0.0)

    # exposure：一定要由 runner/logs 算出來傳進來（不然很難準確復原）
    if exposure is None:
        exposure = pd.Series(0.0, index=equity.index, name="exposure")

    fig_main = plot_vectorbt_like(
        price=price,
        equity=equity,
        fills=fills,
        benchmark_close=benchmark_close,
        out_dir=out_dir,
        filename=main_filename,
        show=show,
        height=height,
        width=width,
    )

    fig_diag = plot_spot_diagnostics(
        equity=equity,
        fees=fees,
        exposure=exposure,
        trades=trades,
        out_dir=out_dir,
        filename=diag_filename,
        show=show,
        height=800,
        width=width,
    )

    return {
        "fig_portfolio": fig_main,
        "fig_diagnostics": fig_diag,
        "trades": trades,
        "fees": fees,
        "exposure": exposure,
    }

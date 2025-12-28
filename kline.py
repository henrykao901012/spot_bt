import pandas as pd
from typing import Union, Iterator, Dict


class Kline:
    """
    Binance K-line wrapper for CSV inputs.

    Expected columns:
    Open time, Open, High, Low, Close, Volume, ...
    """

    BINANCE_COLUMNS = [
        "Open time",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "Close time",
        "Quote asset volume",
        "Number of trades",
        "Taker buy base asset volume",
        "Taker buy quote asset volume",
        "Ignore",
    ]

    def __init__(self, df: Union[pd.DataFrame, str]):
        def _normalize_col(name: str) -> str:
            return name.replace(" ", "").replace("_", "").lower()

        def _normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
            norm_to_canonical = {
                _normalize_col(col): col for col in self.BINANCE_COLUMNS
            }
            rename_map = {}
            for col in frame.columns:
                norm = _normalize_col(col)
                if norm in norm_to_canonical:
                    rename_map[col] = norm_to_canonical[norm]
            if rename_map:
                frame = frame.rename(columns=rename_map)
            return frame

        def _normalize_epoch_ms(series: pd.Series) -> pd.Series:
            """Coerce epoch to milliseconds regardless of seconds/microseconds/nanoseconds input."""
            s = pd.to_numeric(series, errors="coerce")
            if s.empty:
                return s
            mask_ns = s > 1e17  # nanoseconds
            mask_us = (s > 1e14) & ~mask_ns  # microseconds
            mask_sec = s < 1e11  # seconds
            s.loc[mask_ns] = (s.loc[mask_ns] / 1_000_000).round()
            s.loc[mask_us] = (s.loc[mask_us] / 1_000).round()
            s.loc[mask_sec] = s.loc[mask_sec] * 1000
            return s.astype("int64")

        if isinstance(df, str):
            with open(df, "r") as f:
                first_line = f.readline().strip()
                f.seek(0)
                first_cells = [cell.strip() for cell in first_line.split(",")]
                normalized_first = {
                    _normalize_col(cell) for cell in first_cells if cell
                }
                expected = {_normalize_col(col) for col in self.BINANCE_COLUMNS}
                has_header = len(normalized_first & expected) >= 4

            if has_header:
                df = pd.read_csv(df, low_memory=False)
            else:
                df = pd.read_csv(
                    df, header=None, names=self.BINANCE_COLUMNS, low_memory=False
                )

        if isinstance(df, pd.DataFrame):
            df = _normalize_columns(df)
            if (
                "Open time" not in df.columns
                and {"Open", "High", "Low", "Close"}.issubset(df.columns)
                and pd.api.types.is_datetime64_any_dtype(df.index)
            ):
                df = df.reset_index().rename(columns={"index": "Open time"})

        required_cols = ["Open time", "Open", "High", "Low", "Close"]
        if not all(col in df.columns for col in required_cols):
            if len(df.columns) >= 5:
                df.columns = self.BINANCE_COLUMNS[: len(df.columns)]
            else:
                raise AssertionError(f"Kline missing required columns: {required_cols}")

        numeric_cols = ["Open time", "Open", "High", "Low", "Close", "Volume"]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=numeric_cols)

        df["Open time"] = _normalize_epoch_ms(df["Open time"])
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            df[col] = df[col].astype(float)

        df["Open time"] = pd.to_datetime(df["Open time"], unit="ms")
        df = df.set_index("Open time")

        self.df = df
        self.open = df["Open"]
        self.high = df["High"]
        self.low = df["Low"]
        self.close = df["Close"]
        self.volume = df["Volume"]
        self.close_time = df.get("Close time", None)

    def __len__(self):
        return len(self.df)

    def head(self, n=5):
        return self.df.head(n)

    def __repr__(self):
        return (
            f"<Kline len={len(self.df)} from {self.df.index[0]} to {self.df.index[-1]}>"
        )

    # -------------------------------------------------
    # ⭐ 關鍵：讓 spot_bt runner 直接用
    # -------------------------------------------------
    def iter_bars(self) -> Iterator[Dict[str, float]]:
        """
        Yield bars in spot_bt standard format:
        {ts, o, h, l, c, v}
        """
        for ts, r in self.df.iterrows():
            yield {
                "ts": ts.value // 1_000_000,  # ms epoch
                "o": float(r["Open"]),
                "h": float(r["High"]),
                "l": float(r["Low"]),
                "c": float(r["Close"]),
                "v": float(r["Volume"]),
            }

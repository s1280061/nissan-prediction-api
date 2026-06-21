"""Yahoo Finance から日産株のOHLCVを取得(yfinance)。現実の値のみ。"""
from __future__ import annotations

import pandas as pd
import yfinance as yf

TICKER = "7201.T"


def fetch_ohlcv(period: str = "max", start: str | None = None) -> pd.DataFrame:
    """日次OHLCVを取得。列: open/high/low/close/volume, index=date(tz-naive)。"""
    kwargs = dict(interval="1d", auto_adjust=True, progress=False)
    if start:
        df = yf.download(TICKER, start=start, **kwargs)
    else:
        df = yf.download(TICKER, period=period, **kwargs)
    if df.empty:
        raise RuntimeError("Yahoo Finance からデータを取得できませんでした")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"
    return df

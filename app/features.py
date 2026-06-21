"""日産株の特徴量生成。

stock_predictor/src/build_dataset.py の「日産OHLCV由来(Experiment A)」特徴量と
完全に同一ロジック。学習(train.py)と推論(main.py)で共有して整合性を保証する。
外部指標(S&P500等)は使わない → 推論時に日産株価だけ取得すればよい。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# 学習・推論で固定の特徴量順序(33個)
FEATURE_COLS = [
    "ret_1d", "ret_3d", "ret_5d", "ret_10d", "ret_20d",
    "ma5_diff", "ma20_diff", "ma60_diff",
    "volatility_5d", "volatility_20d", "volatility_60d",
    "volume_ratio_5d", "volume_ratio_20d",
    "rsi_14", "macd", "macd_signal", "macd_hist",
    "high_low_range", "body_size", "upper_shadow", "lower_shadow",
    "days_since_20d_high", "days_since_60d_high", "days_since_20d_low", "days_since_60d_low",
    "atr_14", "atr_20", "atr_ratio_14", "atr_ratio_20",
    "bb_width", "bb_position", "volume_spike_2x", "volume_spike_3x",
]

# SHAP表示用の見やすいラベル
FEATURE_LABELS = {
    "ret_1d": "Return 1D", "ret_3d": "Return 3D", "ret_5d": "Return 5D",
    "ret_10d": "Return 10D", "ret_20d": "Return 20D",
    "ma5_diff": "MA5 Gap", "ma20_diff": "MA20 Gap", "ma60_diff": "MA60 Gap",
    "volatility_5d": "Volatility 5D", "volatility_20d": "Volatility 20D",
    "volatility_60d": "Volatility 60D",
    "volume_ratio_5d": "Volume Ratio 5D", "volume_ratio_20d": "Volume Ratio 20D",
    "rsi_14": "RSI 14", "macd": "MACD", "macd_signal": "MACD Signal", "macd_hist": "MACD Hist",
    "high_low_range": "High-Low Range", "body_size": "Candle Body",
    "upper_shadow": "Upper Shadow", "lower_shadow": "Lower Shadow",
    "days_since_20d_high": "Days Since 20D High", "days_since_60d_high": "Days Since 60D High",
    "days_since_20d_low": "Days Since 20D Low", "days_since_60d_low": "Days Since 60D Low",
    "atr_14": "ATR 14", "atr_20": "ATR 20",
    "atr_ratio_14": "ATR Ratio 14", "atr_ratio_20": "ATR Ratio 20",
    "bb_width": "Bollinger Width", "bb_position": "Bollinger Position",
    "volume_spike_2x": "Volume Spike 2x", "volume_spike_3x": "Volume Spike 3x",
}

TARGET_THRESHOLD = 0.05  # 5営業日後リターン >= +5% を正例
HORIZON = 5


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss + 1e-9)
    return 100 - 100 / (1 + rs)


def _macd(close: pd.Series):
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    line = ema12 - ema26
    signal = line.ewm(span=9, adjust=False).mean()
    return line, signal, line - signal


def _atr(df: pd.DataFrame, n: int) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    prev = c.shift(1)
    tr = pd.concat([(h - l), (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def _days_since_high(close: pd.Series, window: int) -> pd.Series:
    return close.rolling(window).apply(lambda x: window - 1 - np.argmax(x), raw=True)


def _days_since_low(close: pd.Series, window: int) -> pd.Series:
    return close.rolling(window).apply(lambda x: window - 1 - np.argmin(x), raw=True)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """OHLCV(列: open/high/low/close/volume, index=date) から特徴量を生成。"""
    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]
    f = pd.DataFrame(index=df.index)

    for n in (1, 3, 5, 10, 20):
        f[f"ret_{n}d"] = c.pct_change(n)
    for n in (5, 20, 60):
        f[f"ma{n}_diff"] = c / c.rolling(n).mean() - 1
    ret1 = c.pct_change()
    for n in (5, 20, 60):
        f[f"volatility_{n}d"] = ret1.rolling(n).std()
    for n in (5, 20):
        f[f"volume_ratio_{n}d"] = v / v.rolling(n).mean()

    f["rsi_14"] = _rsi(c, 14)
    f["macd"], f["macd_signal"], f["macd_hist"] = _macd(c)

    f["high_low_range"] = (h - l) / c
    f["body_size"] = (c - o) / o
    f["upper_shadow"] = (h - np.maximum(o, c)) / c
    f["lower_shadow"] = (np.minimum(o, c) - l) / c

    f["days_since_20d_high"] = _days_since_high(c, 20)
    f["days_since_60d_high"] = _days_since_high(c, 60)
    f["days_since_20d_low"] = _days_since_low(c, 20)
    f["days_since_60d_low"] = _days_since_low(c, 60)

    f["atr_14"] = _atr(df, 14)
    f["atr_20"] = _atr(df, 20)
    f["atr_ratio_14"] = f["atr_14"] / c
    f["atr_ratio_20"] = f["atr_20"] / c

    ma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    upper, lower = ma20 + 2 * std20, ma20 - 2 * std20
    f["bb_width"] = (upper - lower) / ma20
    f["bb_position"] = (c - lower) / (upper - lower)

    vma20 = v.rolling(20).mean()
    f["volume_spike_2x"] = (v > 2 * vma20).astype(int)
    f["volume_spike_3x"] = (v > 3 * vma20).astype(int)

    return f.replace([np.inf, -np.inf], np.nan)


def build_target(close: pd.Series) -> pd.Series:
    fwd = close.shift(-HORIZON) / close - 1
    return (fwd >= TARGET_THRESHOLD).astype(int)

"""推論ロジック: 最新の特徴量から確率・シグナル・SHAPを計算する。"""
from __future__ import annotations

import os
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier

from app.data import fetch_ohlcv
from app.features import FEATURE_COLS, FEATURE_LABELS, HORIZON, build_features

MODEL_PATH = os.getenv("MODEL_PATH", "app/models/model.joblib")

# 実バックテスト(Walk-Forward, 13.2年, threshold 0.55)の結果
BACKTEST_METRICS = {
    "rocAuc": 0.621,
    "sharpe": 0.60,
    "winRate": 0.597,
    "cagr": 0.096,
    "maxDrawdown": -0.269,
    "backtestYears": 13.2,
}


class Predictor:
    def __init__(self, path: str = MODEL_PATH):
        bundle = joblib.load(path)
        self.model = bundle["model"]
        self.features = bundle["features"]
        self.meta = {k: v for k, v in bundle.items() if k not in ("model", "features")}
        self.explainer = shap.TreeExplainer(self.model)

    def predict(self) -> dict:
        # 1. 現実の株価を取得(直近2年で60日ローリングに十分)
        df = fetch_ohlcv(period="2y")
        # 2. 特徴量生成 → 最新の確定行
        feats = build_features(df).dropna(subset=FEATURE_COLS)
        if feats.empty:
            raise RuntimeError("特徴量を計算できる十分な履歴がありません")
        last = feats.iloc[[-1]]
        as_of = last.index[-1]
        X = last[self.features].values

        # 3. 推論
        proba = float(self.model.predict_proba(X)[0, 1])
        signal, confidence = signal_from_probability(proba)

        # 4. SHAP(正例クラスへの寄与)
        shap_list = self._shap(X)

        # 5. JSON
        return {
            "probability": round(proba, 4),
            "signal": signal,
            "confidence": confidence,
            "horizonDays": HORIZON,
            "targetReturn": 0.05,
            "updatedAt": datetime.now(timezone.utc).isoformat(),
            "asOf": as_of.strftime("%Y-%m-%d"),
            "price": round(float(df["close"].iloc[-1]), 2),
            "shap": shap_list,
            "metrics": BACKTEST_METRICS,
            "model": {
                "type": "LightGBM",
                "trainStart": self.meta.get("train_start"),
                "trainEnd": self.meta.get("train_end"),
                "trainedRows": self.meta.get("trained_rows"),
            },
        }

    def history(self, days: int = 90) -> dict:
        """直近days営業日の「予測確率 vs 実際に+5%到達したか」の記録を返す。

        重要: 本番モデルは全期間で学習済み(直近はin-sample)なので、そのまま使うと
        丸暗記で的中率が水増しされる。ここでは評価ウィンドウより前のデータだけで
        学習し直したモデルで予測する out-of-sample 評価にして、正直な実績を出す。
        直近HORIZON営業日は5日後リターンが未確定のため pending。"""
        df = fetch_ohlcv(period="3y")
        feats = build_features(df).dropna(subset=FEATURE_COLS)
        dates = feats.index
        close = df["close"].reindex(dates)
        fwd = (df["close"].shift(-HORIZON) / df["close"] - 1).reindex(dates)
        y = (fwd.values >= 0.05).astype(float)  # NaN由来はFalse扱いだが下でpending除外

        n = len(dates)
        split = max(60, n - days)  # 評価ウィンドウ = 直近days
        # 学習: split より前、かつ5日後リターンが確定している行のみ
        train_idx = [i for i in range(split) if not pd.isna(fwd.iloc[i])]
        Xtr = feats[self.features].values[train_idx]
        ytr = y[train_idx]
        oos_model = LGBMClassifier(
            n_estimators=400, num_leaves=31, max_depth=6, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            class_weight="balanced", random_state=0, n_jobs=-1, verbose=-1,
        ).fit(Xtr, ytr)

        proba = np.full(n, np.nan)
        proba[split:] = oos_model.predict_proba(feats[self.features].values[split:])[:, 1]

        rows = []
        for i in range(split, n):
            p = float(proba[i])
            fr = fwd.iloc[i]
            pending = bool(pd.isna(fr))
            actual_up = None if pending else int(fr >= 0.05)
            correct = None if pending else bool((p >= 0.5) == (actual_up == 1))
            rows.append({
                "date": dates[i].strftime("%Y-%m-%d"),
                "price": round(float(close.iloc[i]), 2),
                "probability": round(p, 4),
                "futureRet5d": None if pending else round(float(fr), 4),
                "actualUp": actual_up,
                "correct": correct,
            })

        ev = [r for r in rows if r["correct"] is not None]
        acc = round(sum(r["correct"] for r in ev) / len(ev), 4) if ev else None
        buy = [r for r in ev if r["probability"] >= 0.65]
        buy_hit = round(sum(r["actualUp"] for r in buy) / len(buy), 4) if buy else None
        pos = [r for r in ev if r["actualUp"] == 1]
        return {
            "history": rows[::-1],  # 新しい順
            "summary": {
                "evaluated": len(ev),
                "accuracy": acc,
                "buySignals": len(buy),
                "buyHitRate": buy_hit,
                "baseRate": round(len(pos) / len(ev), 4) if ev else None,
                "pending": sum(1 for r in rows if r["correct"] is None),
            },
        }

    def _shap(self, X: np.ndarray, top: int = 5) -> list[dict]:
        sv = self.explainer.shap_values(X)
        if isinstance(sv, list):  # 二値で list を返す版
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        row = sv[0]
        order = np.argsort(np.abs(row))[::-1][:top]
        out = []
        for i in order:
            name = self.features[i]
            val = float(row[i])
            out.append({
                "feature": name,
                "label": FEATURE_LABELS.get(name, name),
                "value": round(val, 4),
                "direction": "positive" if val >= 0 else "negative",
            })
        return out


def signal_from_probability(p: float) -> tuple[str, str]:
    if p >= 0.8:
        signal = "Strong Buy"
    elif p >= 0.65:
        signal = "Buy"
    elif p >= 0.45:
        signal = "Neutral"
    else:
        signal = "Avoid"

    if p >= 0.75 or p < 0.30:
        confidence = "High"
    elif p >= 0.55:
        confidence = "Medium"
    else:
        confidence = "Low"
    return signal, confidence

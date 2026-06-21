"""学習済みLightGBMモデルを生成して app/models/model.joblib に保存する。

実行:
    python train.py

- データ: yfinance で日産(7201.T)を 2010-01-01 〜 最新まで取得
- 特徴量: app/features.py(Experiment A, 33特徴量)
- ターゲット: 5営業日後リターン >= +5%
- モデル: LightGBM (class_weight='balanced')

デプロイ前にローカルで一度実行し、生成された model.joblib をイメージに同梱する。
"""
from __future__ import annotations

import joblib
import numpy as np
from lightgbm import LGBMClassifier

from app.data import fetch_ohlcv
from app.features import FEATURE_COLS, HORIZON, build_features, build_target

MODEL_PATH = "app/models/model.joblib"


def main() -> None:
    print("Yahoo Finance から日産株を取得中 (2010-01-01〜最新)...")
    df = fetch_ohlcv(start="2010-01-01")
    print(f"  OHLCV {len(df)}行 ({df.index.min().date()}〜{df.index.max().date()})")

    feats = build_features(df)
    target = build_target(df["close"])
    data = feats.copy()
    data["target"] = target
    # 特徴量欠損(先頭60日)と未来未確定(末尾HORIZON)を除外
    data = data.dropna(subset=FEATURE_COLS).iloc[:-HORIZON]

    X = data[FEATURE_COLS].values
    y = data["target"].values
    print(f"  学習サンプル {len(y)} / 正例率 {y.mean():.3f}")

    model = LGBMClassifier(
        n_estimators=400, num_leaves=31, max_depth=6, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        class_weight="balanced", random_state=0, n_jobs=-1, verbose=-1,
    )
    model.fit(X, y)

    joblib.dump(
        {
            "model": model,
            "features": FEATURE_COLS,
            "trained_rows": int(len(y)),
            "train_start": str(df.index.min().date()),
            "train_end": str(df.index.max().date()),
            "positive_rate": float(y.mean()),
        },
        MODEL_PATH,
    )
    print(f"保存: {MODEL_PATH}")

    imp = sorted(zip(FEATURE_COLS, model.feature_importances_), key=lambda t: -t[1])[:8]
    print("重要度 Top8:", [f"{k}={v}" for k, v in imp])


if __name__ == "__main__":
    main()

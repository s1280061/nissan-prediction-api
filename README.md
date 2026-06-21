# Nissan AI Prediction API (FastAPI + LightGBM + SHAP)

日産自動車(7201.T)の「**5営業日以内に +5% 以上上昇する確率**」を、
学習済み LightGBM モデルで推論し SHAP とともに返す推論API。

```
Next.js (Vercel)  ──HTTP──▶  FastAPI  ──▶  LightGBM  ──▶  SHAP
                                  │
                                  └─▶ Yahoo Finance (現実の株価)
```

> 株価はモック・シミュレーションではなく、**yfinance 経由の現実の値**を毎リクエスト取得します。

## エンドポイント

| Method | Path | 説明 |
|---|---|---|
| GET | `/health` | ヘルスチェック(モデルロード状態) |
| GET | `/predict` | 最新の現実株価から推論 |

### `/predict` レスポンス例

```json
{
  "probability": 0.5043,
  "signal": "Neutral",
  "confidence": "Low",
  "horizonDays": 5,
  "targetReturn": 0.05,
  "asOf": "2026-06-19",
  "price": 327.8,
  "shap": [
    { "feature": "atr_ratio_20", "label": "ATR Ratio 20", "value": 1.0529, "direction": "positive" }
  ],
  "metrics": { "rocAuc": 0.621, "sharpe": 0.6, "winRate": 0.597, "cagr": 0.096, "maxDrawdown": -0.269, "backtestYears": 13.2 },
  "model": { "type": "LightGBM", "trainStart": "2010-01-04", "trainEnd": "2026-06-19", "trainedRows": 3981 }
}
```

判定ロジック: `>=0.80` Strong Buy / `>=0.65` Buy / `>=0.45` Neutral / それ未満 Avoid。

## 推論パイプライン

1. `app/data.py` — yfinance で日産の直近2年の日次OHLCVを取得(現実値)
2. `app/features.py` — `build_dataset.py` と同一ロジックで 33 特徴量を生成(Experiment A)
3. `app/inference.py` — 学習済み LightGBM で `predict_proba`
4. SHAP(TreeExplainer)で寄与度を計算し Top5 を返却

## 構成

```
nissan-prediction-api/
├─ app/
│  ├─ main.py          # FastAPI (/health, /predict)
│  ├─ inference.py     # 推論 + SHAP + シグナル判定
│  ├─ features.py      # 特徴量生成(学習・推論で共有)
│  ├─ data.py          # yfinance 取得
│  └─ models/
│     └─ model.joblib  # 学習済みモデル(train.py が生成)
├─ train.py            # モデル学習スクリプト
├─ requirements.txt
├─ Dockerfile
├─ render.yaml         # Render 用
└─ railway.json        # Railway 用
```

## ローカル実行

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\activate   /  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 1. モデルを学習(Yahoo から取得 → app/models/model.joblib を生成)
python train.py

# 2. API 起動
uvicorn app.main:app --host 0.0.0.0 --port 8000

# 3. 動作確認
curl http://localhost:8000/health
curl http://localhost:8000/predict
```

## Docker

```bash
# モデルを先に生成しておく(イメージに同梱される)
python train.py

docker build -t nissan-prediction-api .
docker run -p 8000:8000 nissan-prediction-api
```

## デプロイ

### Render（推奨・無料枠あり）

1. このディレクトリを GitHub に push（`app/models/model.joblib` も**コミットに含める**）
2. [Render](https://dashboard.render.com/) → **New → Web Service** → リポジトリを選択
3. Render が `render.yaml`（Docker, `healthCheckPath: /health`）を検出
4. デプロイ完了後の URL（例 `https://nissan-prediction-api.onrender.com`）を控える

> 無料プランは一定時間アクセスが無いとスリープします。初回リクエストは数十秒かかることがあります（Next.js 側はタイムアウト時に内蔵値へフォールバック）。

### Railway

1. GitHub に push（モデル同梱）
2. [Railway](https://railway.app/) → **New Project → Deploy from GitHub repo**
3. `railway.json` / `Dockerfile` を自動検出。`healthcheckPath: /health`
4. **Settings → Networking → Generate Domain** で公開URLを発行

### Next.js(Vercel) との接続

Vercel プロジェクトの **Environment Variables** に以下を設定して再デプロイ:

```
PREDICTION_API_URL = https://<your-api-host>   # 末尾スラッシュ不要
```

Next.js の `/api/prediction` が自動で `${PREDICTION_API_URL}/predict` を呼びます。
未設定・接続失敗時は内蔵のバックテスト結果にフォールバックするため、アプリは常に動作します。

## モデル更新

最新データで学習し直す場合は `python train.py` を再実行して `model.joblib` を更新し、
再デプロイ（push）してください。定期実行する場合は cron / GitHub Actions などを利用できます。

## 注意

研究・教育目的のデモであり、投資助言ではありません。

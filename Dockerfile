FROM python:3.11-slim

# LightGBM の実行に必要な OpenMP ランタイム
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# アプリ本体 + 学習済みモデル(app/models/model.joblib)
COPY app ./app

# Render / Railway は $PORT を注入する。デフォルト8000。
ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]

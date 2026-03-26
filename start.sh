#!/bin/bash
set -e

echo "🚀 [1/2] 啟動前置作業：掃描 S3 並同步圖片至 Qdrant (main.py)..."
python main.py

echo "✅ [2/2] Qdrant 索引庫準備就緒，啟動 FastAPI 伺服器..."
python fastapi_app.py --host 0.0.0.0 --port 8000

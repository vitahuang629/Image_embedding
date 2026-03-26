# 使用官方 Python 3.11 Slim 版本作為基底，體積小且安全
FROM python:3.11-slim

# 設定工作目錄
WORKDIR /app

# 設定環境變數 (不產生 .pyc 檔，且 terminal 輸出不緩衝)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# 安裝系統層級依賴 (cv2 / easyocr 需要 libGL)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 安裝 uv 作為依賴管理員
RUN pip install --no-cache-dir uv

# 1. 直接將你本機的所有專案檔案複製到了 Docker 內
# 這樣 uv 在讀取 pyproject.toml 時，就能順利找到 README.md 或其他設定檔
COPY . .

# 加上 --index-strategy unsafe-best-match 讓 uv 跨庫尋找最新版
RUN uv pip install --system . \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match

# 暴露 FastAPI 的預設 Port
EXPOSE 8000

# 預設啟動命令：執行串接好的啟動腳本
CMD ["bash", "start.sh"]

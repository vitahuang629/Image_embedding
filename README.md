# AI Agent Image Response API

此專案是一支協助 AI Agent 在對話流程中動態回覆客人相關圖片的輔助 API。

## 💡 專案核心與運作機制

在醫美診所的諮詢情境中，經常需要傳送許多療程對比照、衛教圖片或宣傳圖給客人。與其在 LangGraph 內部寫死一長串複雜的 `if-else` 判斷式來指定哪種問題要傳哪張圖，本系統提供了更智慧的解決方案：

1. **OCR（字元辨識）優先匹配**：因為醫美相關的圖片大多會帶有文字（如療程名稱、功效等），所以系統會定期讀取放置於 AWS S3 上的診所圖片，並優先使用 OCR 進行第一次處理，精準擷取圖片上的文字片段。
2. **CLIP 輔助分析影像內容**：若遇到沒有文字（或文字無法辨識）的圖片，系統會自動使用 CLIP 模型去看圖片的內容與語意。
3. **智慧提取回覆**：當使用者詢問相關療程時，API 可以自動以這兩層機制（文字+影像特徵）進行混合檢索，給出最適合回應客人的圖片，大幅減少寫死節點的維護負擔。

## 📸 Demo 展示

![Demo](Image_Response_Demo.png)

## 🚀 系統安裝與執行方式

### 準備工作
請確保你在專案根目錄下建立好 `.env` 檔案，填寫必要的連接金鑰（例如 AWS IAM 權限、資料庫或是模型 API 金鑰）。

### 部署方式一：使用 Docker Compose (與 Portainer / AWS ECS 整合)

如果你要部署到伺服器，專案內已經準備好了 Docker 配置檔。

1. 確保 `.env` 就緒，且主機有存放 `qdrant_data` 的磁碟區。
2. 開啟終端機並執行：
   ```bash
   docker-compose up -d
   ```
3. 容器啟動後，本機端的 `1122` port 會映射到容器內的 `8000` port。

### 部署方式二：本地端開發與測試

專案使用 `uv` 來管理 Python 套件與虛擬環境。

1. **建立虛擬環境與安裝依賴：**
   推薦使用 `uv`：
   ```bash
   uv sync
   ```
2. **啟動 FastAPI 服務：**
   可以使用 Python 直接執行（請套用虛擬環境）：
   ```bash
   uv run fastapi_app.py
   # 若未安裝 uv，可手動啟用 .venv 後執行 python fastapi_app.py
   ```
   API 預設會在 `http://localhost:8000` 或設定檔指定的 port 上運行。你可以前往 `http://localhost:<PORT>/docs` 檢視 OpenAPI 測試介面。

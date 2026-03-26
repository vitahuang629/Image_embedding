import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchText, Prefetch
from sentence_transformers import SentenceTransformer
import torch

# 定義請求與回應的資料模型
class SearchRequest(BaseModel):
    query: str

class SearchResult(BaseModel):
    url: str
    ocr_text: str
    score: float

class SearchResponse(BaseModel):
    results: List[SearchResult]

# 建立 FastAPI 應用程式
app = FastAPI(
    title="醫美圖片語意搜尋 API",
    description="透過 /docs 可以直接測試圖片的語意與 OCR 搜尋功能",
    version="1.0.0",
    root_path="/clinics_image_embedding_api"
)

# 設備設定
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# 1. 初始化模型
print("正在載入 CLIP 模型 (clip-ViT-B-32)...")
clip_model = SentenceTransformer('clip-ViT-B-32', device=device)

print("正在載入 Multilingual-E5 模型 (intfloat/multilingual-e5-large)...")
semantic_model = SentenceTransformer('intfloat/multilingual-e5-large', device=device)

# 2. 初始化 Qdrant
client = QdrantClient(path='image_store')

@app.get("/")
def read_root():
    return {
        "status": "API is running!",
        "message": "前往 /docs 測試 API"
    }

@app.post("/api/search", response_model=SearchResponse)
def search_api(request: SearchRequest):
    query_text = request.query.strip()
    
    if not query_text:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    # A. 產生搜尋向量
    # 1. 視覺向量 (CLIP)
    visual_query = clip_model.encode(query_text, normalize_embeddings=True)
    
    # 2. 語意向量 (E5)
    semantic_query = semantic_model.encode(f"query: {query_text}", normalize_embeddings=True)

    # B. 執行混合檢索
    # 使用 Prefetch 來合併不同維度的搜尋結果
    text_filter = Filter(must=[FieldCondition(key="ocr_text", match=MatchText(text=query_text))])
    
    try:
        search_results = client.query_points(
            collection_name='images',
            prefetch=[
                # 第一路：精確文字匹配
                Prefetch(
                    query=semantic_query, 
                    using="textual_semantic", 
                    filter=text_filter, 
                    limit=5
                ),
                # 第二路：語意向量搜尋 (AI 聯想核心)
                Prefetch(
                    query=semantic_query, 
                    using="textual_semantic", 
                    limit=10
                ),
                # 第三路：視覺特徵搜尋 (視覺補位)
                Prefetch(
                    query=visual_query, 
                    using="visual", 
                    limit=5
                )
            ],
            query=semantic_query, # 最終排序基準
            using="textual_semantic",
            limit=10, # 回傳最多 10 筆
            score_threshold=0.3
        ).points
    except Exception as e:
        print(f"Search Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    # C. 格式化並加權結果 (策略 A)
    results = []
    query_lower = query_text.lower()
    
    for r in search_results:
        # 從 Qdrant payload 取出儲存的資料 (S3 URL 與 OCR 文字)
        s3_url = r.payload.get('s3_url', '')
        ocr_text = r.payload.get('ocr_text', '')
        score = float(r.score)
        
        # 策略 A: 如果使用者的搜尋字眼「完全命中」OCR 的文字內容，給予巨大的加分 (強制排第一)
        if query_lower in ocr_text.lower():
            score += 0.5  # Boost 分數
            
        results.append(SearchResult(
            url=s3_url,
            ocr_text=ocr_text,
            score=round(score, 4)
        ))

    # 針對加權後的分數重新排序 (由高到低)
    results.sort(key=lambda x: x.score, reverse=True)

    # 依照你的設定，回傳全部結果讓前端顯示
    if results:
        top_result = results[0]
        return SearchResponse(results=[top_result])
    return SearchResponse(results=[])

if __name__ == "__main__":
    import uvicorn
    # 執行 Uvicorn 伺服器
    uvicorn.run(app, host="0.0.0.0", port=8000)

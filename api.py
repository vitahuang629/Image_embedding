import os
from flask import Flask, request, jsonify
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchText, Prefetch
from sentence_transformers import SentenceTransformer
import torch

app = Flask(__name__)

# 設備設定
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# 1. 初始化模型
print("正在載入 CLIP 模型 (clip-ViT-B-32)...")
clip_model = SentenceTransformer('clip-ViT-B-32', device=device)

print("正在載入 Multilingual-E5 模型 (intfloat/multilingual-e5-large)...")
semantic_model = SentenceTransformer('intfloat/multilingual-e5-large', device=device)

# 2. 初始化 Qdrant
# 確保資料庫路徑存在，且與 main.py 的路徑一致
client = QdrantClient(path='image_store')

@app.route('/', methods=['GET'])
def index():
    return jsonify({
        "status": "API is running!",
        "message": "Use POST /api/search with a JSON payload {'query': 'your text'} to search for images."
    })

@app.route('/api/search', methods=['POST'])
def search_api():
    data = request.get_json(silent=True) or {}
    query_text = data.get('query', '')
    
    if not query_text:
        return jsonify({"results": []}), 400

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
        return jsonify({"error": str(e)}), 500

    # C. 格式化結果
    results = []
    for r in search_results:
        # 從 Qdrant payload 取得儲存的資料
        s3_url = r.payload.get('s3_url', '')
        ocr_text = r.payload.get('ocr_text', '')
        score = round(float(r.score), 4)
        
        results.append({
            "url": s3_url,
            "ocr_text": ocr_text,
            "score": score
        })

    return jsonify({"results": results})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)

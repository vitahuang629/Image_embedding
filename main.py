import os
import easyocr
import torch
import numpy as np
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct, TextIndexParams, TextIndexType, TokenizerType
import time
import uuid
import boto3
from dotenv import load_dotenv

# 載入環境變數 (.env)
load_dotenv()

# S3 初始化
AWS_ACCESS_KEY_ID = os.environ.get("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.environ.get("AWS_SECRET_ACCESS_KEY")
AWS_REGION = os.environ.get("AWS_REGION")
S3_BUCKET_NAME = os.environ.get("S3_BUCKET_NAME")

# 建立 boto3 客戶端與資源
s3_client = boto3.client(
    's3',
    aws_access_key_id=AWS_ACCESS_KEY_ID,
    aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
    region_name=AWS_REGION
)
s3_resource = boto3.resource(
    's3',
    aws_access_key_id=AWS_ACCESS_KEY_ID,
    aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
    region_name=AWS_REGION
)

# 確保暫存目錄存在
os.makedirs('temp_images', exist_ok=True)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Using device: {device}')

# 1. 初始化模型
print("正在載入 CLIP 模型 (clip-ViT-B-32)...")
clip_model = SentenceTransformer('clip-ViT-B-32', device=device)

print("正在載入 Multilingual-E5 模型 (intfloat/multilingual-e5-large)...")
semantic_model = SentenceTransformer('intfloat/multilingual-e5-large', device=device)

# 2. 初始化 OCR
print("正在載入 EasyOCR 模型...")
ocr = easyocr.Reader(['en', 'ch_tra'], gpu=torch.cuda.is_available())

def extract_text_from_image(image_path):
    """強化後的 OCR 提取：降低門檻以捕捉大字，並增加除錯資訊"""
    try:
        results = ocr.readtext(image_path)
        all_texts = []
        for i, (bbox, text, confidence) in enumerate(results):
            if confidence > 0.5:
                all_texts.append(text)
        
        text = ' '.join(all_texts)
        if text:
            print(f'    Combined text: {text[:100]}...')
        return text.strip()
    except Exception as e:
        print(f"    OCR Error: {e}")
        return ""

# 3. 初始化 Qdrant
store_path = 'image_store'
client = QdrantClient(path=store_path)
print(f'Using store path: {store_path}')

# 建立 Collection (防呆: 檢查是否存在，不存在才建立以支援增量更新)
collection_name = 'images'
if not client.collection_exists(collection_name):
    print("Collection 不存在，正在建立三路向量 Collection 與全文檢索索引...")
    # 使用三路向量策略：'visual' (CLIP), 'textual_semantic' (E5)
    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "visual": VectorParams(size=512, distance=Distance.COSINE),
            "textual_semantic": VectorParams(size=1024, distance=Distance.COSINE)
        }
    )

    # 建立全文檢索索引
    client.create_payload_index(
        collection_name=collection_name,
        field_name="ocr_text",
        field_schema=TextIndexParams(
            type=TextIndexType.TEXT,
            tokenizer=TokenizerType.MULTILINGUAL,
            lowercase=True,
            on_disk=True
        )
    )
    print("設定完成！")
else:
    print(f"Collection '{collection_name}' 已存在。將進行增量更新檢查。")


def get_s3_https_url(bucket_name, region, key):
    # 組態 LINE 可以讀取的 HTTPS 網址
    # 根據不同區域，S3 的標準 URL 會長這樣：https://bucket-name.s3.region.amazonaws.com/key
    return f"https://{bucket_name}.s3.{region}.amazonaws.com/{key}"


# 4. 開始列出 S3 的圖片
print(f"開始掃描 S3 Bucket: {S3_BUCKET_NAME} 內的 LINE_PHOTOS 資料夾 ...")
try:
    bucket = s3_resource.Bucket(S3_BUCKET_NAME)
    # 只列出 LINE_PHOTOS/ 目錄下的檔案
    s3_objects = list(bucket.objects.filter(Prefix='LINE_PHOTOS/'))
except Exception as e:
    print(f"無法存取 S3，請檢查您的 AWS 憑證或網路設定: {e}")
    s3_objects = []

images_to_process = [obj for obj in s3_objects if obj.key.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))]

if not images_to_process:
    print(f"No images found in Bucket '{S3_BUCKET_NAME}' to index.")
else:
    print(f'Found {len(images_to_process)} images in S3. Checking incremental sync...')
    
    indexed_count = 0
    skipped_count = 0

    for obj in images_to_process:
        s3_key = obj.key
        
        # 使用 UUID5 基於 S3 key 產生唯一、決定性的 UUID，用來檢查 Qdrant 是否已經有這張圖
        # 這樣就不會重複處理已經處理過的圖片
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, s3_key))
        
        # 檢查是否已存在
        try:
            records = client.retrieve(
                collection_name=collection_name,
                ids=[point_id],
                with_payload=False,
                with_vectors=False
            )
        except Exception as e:
            records = []
            
        if records:
            # 已經存在，跳過
            skipped_count += 1
            print(f"  [Skip] 已經索引過: {s3_key}")
            continue
            
        # 如果不存在，開始處理
        temp_img_path = os.path.join('temp_images', os.path.basename(s3_key).replace("/", "_"))
        
        try:
            print(f"  [Download] 下載中: {s3_key}")
            # 下載圖片到本地端暫存
            bucket.download_file(s3_key, temp_img_path)
            
            # A. 提取視覺特徵 (CLIP)
            visual_emb = clip_model.encode(temp_img_path, normalize_embeddings=True)
            
            # B. 提取 OCR 文字
            ocr_text = extract_text_from_image(temp_img_path)
            
            # C. 產生文字語意向量 (E5)
            semantic_input = f"passage: {ocr_text}" if ocr_text else "passage: empty"
            textual_semantic_emb = semantic_model.encode(semantic_input, normalize_embeddings=True)

            print(f"  [Index] 寫入 Qdrant: {s3_key}")
            # 產生此圖片的 S3 Public URL
            s3_url = get_s3_https_url(S3_BUCKET_NAME, AWS_REGION, s3_key)

            client.upsert(
                collection_name=collection_name,
                points=[
                    PointStruct(
                        id=point_id, 
                        vector={
                            "visual": visual_emb.tolist(),
                            "textual_semantic": textual_semantic_emb.tolist()
                        }, 
                        payload={
                            's3_key': s3_key, 
                            's3_url': s3_url, 
                            'ocr_text': ocr_text
                        }
                    )
                ]
            )
            indexed_count += 1
            
        except Exception as e:
            print(f"  [Error] 處理 {s3_key} 時發生錯誤: {e}")
        finally:
            # 處理完畢後刪除暫存擋
            if os.path.exists(temp_img_path):
                try:
                    os.remove(temp_img_path)
                except:
                    pass

    print(f'\n同步完成！本次新增 {indexed_count} 筆，跳過 {skipped_count} 筆已經存在的圖片。')

# 清除暫存目錄
if os.path.exists('temp_images'):
    try:
        if not os.listdir('temp_images'):
            os.rmdir('temp_images')
    except:
        pass

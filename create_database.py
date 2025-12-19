import streamlit as st
import pandas as pd
import chromadb
import os
from dotenv import load_dotenv 
import google.generativeai as genai



load_dotenv(override=True) 

api_key = os.getenv("GOOGLE_API_KEY")
#kiểm tra api key
if api_key:
    print(f" Đã tìm thấy Key: {api_key[:5]}...{api_key[-5:]}") 
    genai.configure(api_key=api_key)
else:
    print(" LỖI: Không đọc được Key từ file .env!")

#Cấu hình google AI
genai.configure(api_key=api_key)

print(" Đã nạp API Key thành công.")
def create_dummy_csv():
    df = pd.DataFrame(data)
    df.to_csv("laptop_data.csv", index=False)
    print("Đã tạo file laptop_data.csv mẫu.")

# hàm embedding
def google_embedding_fn(text):
    return genai.embed_content(
        model="models/text-embedding-004",
        content=text,
        task_type="retrieval_document"
    )['embedding']

# lưu db
def build_vector_db():
    #Đọc dữ liệu
    try:
        df = pd.read_csv("laptop_data.csv")
    except FileNotFoundError:
        create_dummy_csv()
        df = pd.read_csv("laptop_data.csv")
    
    #  lưu dl vào thư mục chroma_db
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    
    # Xóa collection cũ để làm mới
    try:
        chroma_client.delete_collection(name="laptop_store")
    except:
        pass
        
    collection = chroma_client.create_collection(name="laptop_store")

    ids = []
    documents = [] # Nội dung text để search
    metadatas = [] # Thông tin chi tiết để hiển thị lại cho khách hàng

    print("Đang xử lý dữ liệu và tạo Vector...")
    
    for index, row in df.iterrows(): 
        # Gộp tất cả thông tin quan trọng vào một chuỗi văn bản để AI hiểu trọn vẹn.
        content_to_embed = f"Tên: {row['name']}. Cấu hình: {row['specs']}. Giá: {row['price']} VNĐ. Mô tả: {row['desc']}"
        
        # Nhúng Vector Gọi API Google
        vector = google_embedding_fn(content_to_embed)
        
        # Thêm vào danh sách
        ids.append(str(row['id']))
        documents.append(content_to_embed) 
        metadatas.append({
            "name": row['name'],
            "price": row['price'],
            "specs": row['specs'],
            "full_info": content_to_embed 
        })
        
        # Lưu vào ChromaDB
        collection.add(
            ids=[str(row['id'])],
            embeddings=[vector],
            metadatas=[{
                "name": row['name'],
                "price": row['price'],
                "specs": row['specs'],
                "full_info": content_to_embed
            }]
        )
        print(f"-> Đã index: {row['name']}")

    print("\nDatabase đã được lưu tại thư mục './chroma_db'")

if __name__ == "__main__":
    build_vector_db()
import streamlit as st
import pandas as pd
import chromadb
import os
from dotenv import load_dotenv # Thêm dòng này
import google.generativeai as genai



load_dotenv(override=True) 

api_key = os.getenv("GOOGLE_API_KEY")

# Đoạn kiểm tra này rất quan trọng
if api_key:
    print(f"✅ Đã tìm thấy Key: {api_key[:5]}...{api_key[-5:]}") # Chỉ hiện đầu và cuối để bảo mật
    genai.configure(api_key=api_key)
else:
    print("❌ LỖI: Không đọc được Key từ file .env!")

# 3. Cấu hình Google AI
genai.configure(api_key=api_key)

print("✅ Đã nạp API Key thành công.")
# --- BƯỚC 1: TẠO DỮ LIỆU GIẢ LẬP (Nếu bpython create_database.pyạn đã có file csv thì bỏ qua bước này) ---
def create_dummy_csv():
    data = [
        {
            "id": "lap01",
            "name": "Acer Nitro 5 Tiger",
            "specs": "CPU i5-12500H, RAM 8GB, SSD 512GB, RTX 3050",
            "price": 19500000,
            "desc": "Laptop gaming quốc dân, tản nhiệt tốt, chiến mượt Liên Minh, FIFA, render video nhẹ, thiết kế hầm hố."
        },
        {
            "id": "lap02",
            "name": "MacBook Air M1",
            "specs": "Apple M1, RAM 8GB, SSD 256GB",
            "price": 18900000,
            "desc": "Mỏng nhẹ, pin trâu 10 tiếng, màn hình Retina chuẩn màu, code dạo, văn phòng, đồ họa 2D cơ bản cực ngon."
        },
        {
            "id": "lap03",
            "name": "Lenovo ThinkPad E14",
            "specs": "i7-1165G7, RAM 16GB, SSD 512GB",
            "price": 22000000,
            "desc": "Bàn phím gõ sướng nhất thế giới, siêu bền bỉ, bảo mật cao, phù hợp lập trình viên (coder), doanh nhân."
        },
        {
            "id": "lap04",
            "name": "Asus TUF Gaming F15",
            "specs": "i7-11800H, RTX 3050Ti, RAM 16GB",
            "price": 21000000,
            "desc": "Cấu hình khủng trong tầm giá, màn hình 144Hz chơi game bắn súng CSGO bao phê, độ bền chuẩn quân đội."
        }
    ]
    df = pd.DataFrame(data)
    df.to_csv("laptop_data.csv", index=False)
    print("Đã tạo file laptop_data.csv mẫu.")

# --- BƯỚC 2: HÀM EMBEDDING ---
# Chúng ta dùng model embedding-004 mới nhất của Google
def google_embedding_fn(text):
    return genai.embed_content(
        model="models/text-embedding-004",
        content=text,
        task_type="retrieval_document"
    )['embedding']

# --- BƯỚC 3: XỬ LÝ VÀ LƯU VÀO DB ---
def build_vector_db():
    # 1. Đọc dữ liệu
    try:
        df = pd.read_csv("laptop_data.csv")
    except FileNotFoundError:
        create_dummy_csv()
        df = pd.read_csv("laptop_data.csv")
    
    # 2. Khởi tạo ChromaDB (lưu tại thư mục ./chroma_db)
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    
    # Xóa collection cũ nếu có để làm mới
    try:
        chroma_client.delete_collection(name="laptop_store")
    except:
        pass
        
    collection = chroma_client.create_collection(name="laptop_store")

    ids = []
    documents = [] # Nội dung text để search
    metadatas = [] # Thông tin chi tiết để hiển thị lại cho khách

    print("Đang xử lý dữ liệu và tạo Vector...")
    
    for index, row in df.iterrows():
        # KỸ THUẬT QUAN TRỌNG: 
        # Gộp tất cả thông tin quan trọng vào một chuỗi văn bản để AI "hiểu" trọn vẹn.
        # Ví dụ: Kết hợp cả tên, cấu hình và mô tả (có chứa từ lóng)
        content_to_embed = f"Tên: {row['name']}. Cấu hình: {row['specs']}. Giá: {row['price']} VNĐ. Mô tả: {row['desc']}"
        
        # Nhúng Vector (Gọi API Google)
        vector = google_embedding_fn(content_to_embed)
        
        # Thêm vào danh sách
        ids.append(str(row['id']))
        documents.append(content_to_embed) # Cái này dùng để debug nếu cần
        metadatas.append({
            "name": row['name'],
            "price": row['price'],
            "specs": row['specs'],
            "full_info": content_to_embed # Lưu lại để lát nữa đưa cho Gemini đọc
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

    print("\nHOÀN THÀNH! Database đã được lưu tại thư mục './chroma_db'")

if __name__ == "__main__":
    build_vector_db()
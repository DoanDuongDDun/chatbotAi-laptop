import streamlit as st
import chromadb
import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv(override=True) 

api_key = os.getenv("GOOGLE_API_KEY")

# Đoạn kiểm tra này rất quan trọng
if api_key:
    print(f"✅ Đã tìm thấy Key: {api_key[:5]}...{api_key[-5:]}") # Chỉ hiện đầu và cuối để bảo mật
    genai.configure(api_key=api_key)
else:
    print("❌ LỖI: Không đọc được Key từ file .env!")

# --- KIỂM TRA DATABASE ---
db_path = "./chroma_db"
db_exists = os.path.exists(db_path)

if not db_exists:
    # Hiển thị thông báo cảnh báo nổi bật
    st.error("⚠️ Không tìm thấy cơ sở dữ liệu (Database)!")
    st.info("""
    **Vui lòng làm theo các bước sau để khởi tạo dữ liệu:**
    1. Đảm bảo file `laptop_data.csv` đã có trong thư mục.
    2. Mở Terminal/Command Prompt.
    3. Chạy lệnh: `python create_database.py`
    4. Sau khi chạy xong, hãy tải lại (Refresh) trang web này.
    """)
    st.stop() # Dừng ứng dụng tại đây, không chạy các lệnh bên dưới nữa
else:
    try:
        # Nếu thư mục tồn tại, tiến hành kết nối
        chroma_client = chromadb.PersistentClient(path=db_path)
        # Kiểm tra xem collection có tồn tại không
        collections = chroma_client.list_collections()
        if not any(col.name == "laptop_store" for col in collections):
             st.warning("⚠️ Cơ sở dữ liệu trống. Hãy chạy `python create_database.py` để nạp dữ liệu laptop.")
             st.stop()
             
        collection = chroma_client.get_collection(name="laptop_store")
    except Exception as e:
        st.error(f"Lỗi khi kết nối Database: {e}")
        st.stop()

# --- CÁC PHẦN CODE TIẾP THEO (GIAO DIỆN CHAT) CHỈ CHẠY KHI DB ĐÃ SẴN SÀNG ---
# ... (Phần code chat của bạn ở đây)

# Lấy Key từ biến môi trường
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    st.error("Không tìm thấy API Key! Vui lòng kiểm tra file .env")
else:
    genai.configure(api_key=api_key)

# Model Gemini 2.5 Flash
MODEL_ID = 'gemini-2.5-flash' 
model = genai.GenerativeModel(MODEL_ID)

# Kết nối Database
try:
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    collection = chroma_client.get_collection(name="laptop_store")
except Exception as e:
    st.error("Hãy chạy file create_database.py trước!")

# --- HÀM TRUY VẤN RAG ---
def get_relevant_laptops(query, n_results=3):
    query_embedding = genai.embed_content(
        model="models/text-embedding-004",
        content=query,
        task_type="retrieval_query"
    )['embedding']
    
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results
    )
    return results['metadatas'][0]

# --- GIAO DIỆN ---
st.set_page_config(page_title="Laptop AI - Memory", page_icon="🧠")
st.title("🧠 Chatbot Laptop có bộ nhớ (Gemini 2.5)")

# 1. Khởi tạo lịch sử chat nếu chưa có
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Chào bạn! Mình đã sẵn sàng tư vấn laptop. Bạn cần tìm máy cho nhu cầu gì?"}
    ]

# 2. Hiển thị lịch sử chat từ session_state
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 3. Xử lý câu hỏi mới
if prompt := st.chat_input("Nhập câu hỏi tại đây..."):
    # Hiển thị câu hỏi của người dùng
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.spinner("Đang nhớ lại và phân tích..."):
        # Lấy dữ liệu từ RAG dựa trên câu hỏi mới nhất
        related_data = get_relevant_laptops(prompt)
        context = "\n".join([f"- {d['full_info']}" for d in related_data])
        
        # 4. CHUẨN BỊ PROMPT CÓ LỊCH SỬ (CHAT HISTORY)
        # Chúng ta gửi 5-10 câu hội thoại gần nhất để AI không bị quá tải
        history_text = ""
        for msg in st.session_state.messages[-6:-1]: # Lấy 5 tin nhắn gần nhất (trừ tin vừa nhập)
            role = "Khách hàng" if msg["role"] == "user" else "Chuyên gia"
            history_text += f"{role}: {msg['content']}\n"

        full_prompt = f"""
        Bạn là chuyên gia tư vấn laptop chuyên nghiệp.
        
        KHO DỮ LIỆU SẢN PHẨM:
        {context}
        
        LỊCH SỬ TRÒ CHUYỆN GẦN ĐÂY:
        {history_text}
        
        NHIỆM VỤ:
        - Dựa vào Lịch sử trò chuyện để hiểu ngữ cảnh (ví dụ: 'máy đó' nghĩa là máy nào).
        - Dùng Dữ liệu sản phẩm để đưa ra thông tin chính xác.
        - Trình bày bảng so sánh nếu cần thiết.
        - Trả lời câu hỏi mới nhất của Khách hàng: "{prompt}"
        """

        try:
            response = model.generate_content(full_prompt)
            ai_message = response.text
            
            # Hiển thị và lưu câu trả lời của AI
            with st.chat_message("assistant"):
                st.markdown(ai_message)
            st.session_state.messages.append({"role": "assistant", "content": ai_message})
            
        except Exception as e:
            st.error(f"Lỗi: {e}")
import streamlit as st
import chromadb
import google.generativeai as genai
import os

# --- CẤU HÌNH API ---
# Đảm bảo bạn đã điền API Key chính xác vào đây
os.environ["GOOGLE_API_KEY"] = "AIzaSyCIrzGFl2URCKP9gC4JjNsqYfLYh_p-TzQ" 
genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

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
import streamlit as st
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

#kiểm tra db
db_path = "./chroma_db"
db_exists = os.path.exists(db_path)

if not db_exists:
    st.error(" Không tìm thấy cơ sở dữ liệu (Database)!")
    st.info("""tạo lại db""")
    st.stop() 
else:
    try:
        # Nếu thư mục tồn tại thì kết nối
        chroma_client = chromadb.PersistentClient(path=db_path)
        # Kiểm tra collection có tồn tại không
        collections = chroma_client.list_collections()
        if not any(col.name == "laptop_store" for col in collections):
             st.warning(" Cơ sở dữ liệu trống. Hãy nạp dữ liệu laptop.")
             st.stop()
             
        collection = chroma_client.get_collection(name="laptop_store")
    except Exception as e:
        st.error(f"Lỗi khi kết nối Database: {e}")
        st.stop()


api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    st.error("Không tìm thấy API Key")
else:
    genai.configure(api_key=api_key)

MODEL_ID = 'gemini-2.5-flash' 
model = genai.GenerativeModel(MODEL_ID)

# Kết nối Database
try:
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    collection = chroma_client.get_collection(name="laptop_store")
except Exception as e:
    st.error("Hãy chạy file create_database.py trước!")

# hàm rag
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

# giao diện
st.set_page_config(page_title="chat bot tư vấn laptop", page_icon="")
st.title(" Chatbot tư vấn Laptop ")


if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Chào bạn! Mình đã sẵn sàng tư vấn laptop. Bạn cần tìm máy cho nhu cầu gì?"}
    ]

# Hiển thị lịch sử chat
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Xử lý câu hỏi 
if prompt := st.chat_input("Nhập câu hỏi tại đây..."):
    # Hiển thị câu hỏi 
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.spinner("đợi tôi suy nghĩ chút nhé!"):
        # Lấy dữ liệu từ RAG dựa trên câu hỏi mới nhất
        related_data = get_relevant_laptops(prompt)
        context = "\n".join([f"- {d['full_info']}" for d in related_data])
        
        #viết prompt 
        history_text = ""
        for msg in st.session_state.messages[-6:-1]: # Lấy 5 tin nhắn gần nhất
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
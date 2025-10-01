from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import psycopg2
from pgvector.psycopg2 import register_vector
import requests
import os

OLLAMA_URL = "http://125.212.194.219:11434/api/generate"
MODEL = "gemma3:4b"

# Load embedding model
if os.path.exists("./fine_tuned_legal_bge_m3"):
    embed_model = SentenceTransformer("./fine_tuned_legal_bge_m3")
    print("🎯 Using fine-tuned model")
else:
    embed_model = SentenceTransformer("BAAI/bge-m3")
    print("⚠️ Using base model")

# PostgreSQL connection
def get_pg_connection():
    conn = psycopg2.connect(
        dbname="phapluat",
        user="dungnt",
        password="QuangQuan192391@",
        host="103.82.132.127",
        port=5432
    )
    register_vector(conn)
    return conn

# FastAPI app
app = FastAPI(title="RAG pháp luật + LLM Qwen-7B-Chat (Ollama)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # hoặc danh sách domain bạn cho phép
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response models
class AskRequest(BaseModel):
    question: str
    top_k: int = 3
    transaction_id: str

class AskResponse(BaseModel):
    answer: str
    contexts: list

# Retrieve context from DB
def retrieve_law_chunks(question, top_k):
    query_emb = embed_model.encode(question, normalize_embeddings=True)
    conn = get_pg_connection()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT content, embedding <=> %s AS distance
        FROM law_chunks
        ORDER BY embedding <=> %s
        LIMIT %s
        """,
        (query_emb, query_emb, top_k)
    )
    results = cur.fetchall()
    cur.close()
    conn.close()
    return results  # List[Tuple[content, distance]]

# Save chat history
def save_chat_history(transaction_id, role, content):
    conn = get_pg_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO chat_history (transaction_id, role, content) VALUES (%s, %s, %s)",
        (transaction_id, role, content)
    )
    conn.commit()
    cur.close()
    conn.close()
def get_chat_history(transaction_id, limit=10):
    conn = get_pg_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT role, content FROM chat_history WHERE transaction_id=%s ORDER BY id ASC LIMIT %s",
        (transaction_id, limit)
    )
    results = cur.fetchall()
    cur.close()
    conn.close()
    return results  # List[Tuple[role, content]]

# Gửi prompt sang LLM Ollama
def ask_ollama_llm(question, context_chunks, transaction_id, model=MODEL):
    context_text = "\n\n".join([f"- {chunk[0]}" for chunk in context_chunks])
    recent_history = get_chat_history(transaction_id)
    history_text = "\nLịch sử cuộc trò chuyện gần đây:\n"
    if recent_history:
        for role, content in recent_history:
            if role == "user":
                history_text += f"Người dùng: {content}\n"
            elif role == "assistant":
                history_text += f"Trợ lý: {content}\n"
        history_text += "\n"
    prompt = f"""
    Bạn là một chuyên gia tư vấn pháp luật Việt Nam. Hãy trả lời câu hỏi dưới đây một cách ĐẦY ĐỦ và CHI TIẾT, CHỈ DỰA TRÊN CÁC ĐOẠN LUẬT đã cho ở phía dưới.
    
    {history_text}

    Lưu ý QUAN TRỌNG:
    - CHỈ trả lời bằng tiếng Việt. TUYỆT ĐỐI KHÔNG sử dụng tiếng Anh, tiếng Trung hay ngôn ngữ khác.
    - PHẢI trả lời ĐẦY ĐỦ TẤT CẢ thông tin liên quan từ các đoạn trích dẫn luật.
    - KHÔNG bỏ sót bất kỳ chi tiết nào có trong các đoạn luật được cung cấp.
    - KHÔNG tự suy diễn, KHÔNG dùng kiến thức ngoài các đoạn trích dẫn luật bên dưới.
    - Bắt đầu bằng "Xin chào," và kết thúc bằng "Bạn có cần thêm thông tin nào nữa không?"
    - Nếu không tìm thấy thông tin, trả lời: "Xin lỗi, tôi không tìm thấy thông tin trong các đoạn luật đã cho."
    - Trích dẫn cụ thể điều luật khi có thể (ví dụ: "Theo Điều X của Luật Y...")
    Câu hỏi:
    {question}

    Các đoạn trích dẫn luật:
    {context_text}

    Trả lời:
    """
    print("Prompt to LLM:", prompt)
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.2,        # Thấp để đảm bảo tính chính xác pháp lý
            "top_p": 0.85,             # Hạn chế từ vựng để tránh sai lệch
            "top_k": 30,               # Giới hạn lựa chọn từ để tăng độ chính xác
            "repeat_penalty": 1.15,    # Tránh lặp lại điều luật
            "num_predict": 800,        # Đủ dài cho câu trả lời pháp lý chi tiết
            "stop": ["Câu hỏi:", "Human:", "User:"],  # Dừng khi gặp prompt mới
            "num_ctx": 4096           # Context window lớn cho văn bản luật dài
        }
    }
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=600)
        response.raise_for_status()
        result = response.json()
        return result.get("response", "Không nhận được phản hồi từ LLM.")
    except Exception as e:
        return f"Lỗi khi gọi LLM: {e}"

# API endpoint
@app.post("/ask", response_model=AskResponse)
def ask_api(request: AskRequest):
    question_lower = request.question.lower().strip()
    greeting_keywords = [
        # Có dấu
        "xin chào", "chào", "chào bạn", "xin chào bạn",
        # Không dấu
        "xin chao", "chao", "chao ban", "xin chao ban",
        # Tiếng Anh
        "hello", "hi", "hey"
    ]
    goodbye_keywords = [
        # Có dấu
        "tạm biệt", "chào nhé", "bye", "goodbye", "tạm biệt nhé",
        "không cần", "không cần nữa", "cảm ơn", "cám ơn", "thanks",
        "thôi", "hết rồi", "xong rồi", "không còn gì",
        # Không dấu
        "tam biet", "chao nhe", "tam biet nhe", "khong can",
        "khong can nua", "cam on", "cam on ban"
    ]
    if any(keyword in question_lower for keyword in greeting_keywords) and len(question_lower) < 20:
        greeting_response = "Xin chào! Tôi là trợ lý tư vấn pháp luật Việt Nam. Tôi có thể giúp bạn tìm hiểu và giải đáp các vấn đề liên quan đến pháp luật. Bạn có câu hỏi gì cần tư vấn không?"
        
        # Lưu câu trả lời vào lịch sử chat
        # Lưu câu hỏi vào lịch sử chat
        save_chat_history(request.transaction_id, "user", request.question)
        save_chat_history(request.transaction_id, "assistant", greeting_response)
        
        return AskResponse(
            answer=greeting_response,
            contexts=[]
        )
    if any(keyword in question_lower for keyword in goodbye_keywords):
        goodbye_response = "Cảm ơn bạn đã sử dụng dịch vụ tư vấn pháp luật! Hy vọng những thông tin tôi cung cấp sẽ hữu ích cho bạn. Chúc bạn một ngày tốt lành!"
        
        # Lưu câu trả lời vào lịch sử chat
        # Lưu câu hỏi vào lịch sử chat
        save_chat_history(request.transaction_id, "user", request.question)
        save_chat_history(request.transaction_id, "assistant", goodbye_response)
        
        return AskResponse(
            answer=goodbye_response,
            contexts=[]
        )
    # Retrieve top-k context
    contexts = retrieve_law_chunks(request.question, request.top_k)
    distance_threshold = 0.5
    contexts = [c for c in contexts if c[1] < distance_threshold]
    # if not contexts:
    #     raise HTTPException(status_code=404, detail="Không tìm thấy ngữ cảnh liên quan.")
    # lấy lịch sủ chat
    history = get_chat_history(request.transaction_id)
    # Gọi LLM để lấy câu trả lời
    answer = ask_ollama_llm(request.question, contexts,request.transaction_id)
    print(f"Chat history for transaction {request.transaction_id}: {history}")
    # Lưu câu trả lời vào lịch sử chat
    # Lưu câu hỏi vào lịch sử chat
    save_chat_history(request.transaction_id, "user", request.question)
    save_chat_history(request.transaction_id, "assistant", answer)

    # Trả kết quả
    return AskResponse(
        answer=answer,
        contexts=[c[0] for c in contexts]
    )
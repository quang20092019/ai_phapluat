from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import psycopg2
from pgvector.psycopg2 import register_vector
import openai
import os
# Thiết lập endpoint LLM Qwen (OpenAI API compatible)
openai.api_base = "http://localhost:1234/v1"
openai.api_key = "EMPTY"  # Một số server không cần key, nếu cần thì thay vào

# Kết nối và load model embedding
if os.path.exists("./fine_tuned_legal_bge_m3"):
    model = SentenceTransformer("./fine_tuned_legal_bge_m3")
    print("🎯 Using fine-tuned model")
else:
    model = SentenceTransformer("BAAI/bge-m3")
    print("⚠️ Using base model")

# Kết nối PostgreSQL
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
app = FastAPI(title="RAG pháp luật + LLM Qwen3-4B-2507")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # hoặc danh sách domain bạn cho phép
    allow_credentials=True,
    allow_methods=["*"],   # cho phép tất cả method: GET, POST, OPTIONS, ...
    allow_headers=["*"],   # cho phép tất cả header
)

# Input-Output schema
class AskRequest(BaseModel):
    question: str
    top_k: int = 3
    transaction_id : str
class AskResponse(BaseModel):
    answer: str
    contexts: list
def classify_intent(question):
    """
    Phân loại intent của câu hỏi người dùng.

    Trả về:
        - "greeting_or_ability" nếu là chào hỏi hoặc kiểm tra khả năng.
        - "domain_query" nếu là câu hỏi nghiệp vụ cần trả lời chuyên môn.
    """
    greetings = [
        "xin chào", "hello", "chào bạn", "hi", "good morning", "good afternoon", "good evening",
        "bạn khỏe không", "khỏe không", "cảm ơn", "cám ơn", "thank you", "bye", "tạm biệt",
        "tôi muốn hỏi bạn", "cho mình hỏi", "mình muốn hỏi", "mình có thể hỏi", "tôi muốn hỏi", "cho tôi hỏi"
    ]
    check_ability = [
        "bạn có biết", "bạn có tư vấn", "bạn có thể", "bạn làm được", "bạn có hiểu", "bạn biết về",
        "bạn hỗ trợ", "bạn giúp được", "bạn chuyên về", "bạn tư vấn được", "bạn trả lời được",
        "bạn là ai", "bạn là gì", "giới thiệu về bạn", "bạn làm được gì"
    ]
    question_lower = question.lower().strip()
    for phrase in greetings + check_ability:
        if phrase in question_lower:
            return "greeting_or_ability"
    return "domain_query"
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
    # Trả về dạng list [{"role": ..., "content": ...}, ...]
    return [{"role": role, "content": content} for role, content in results]
# Hàm truy vấn semantic search từ DB
def retrieve_law_chunks(question, top_k):
    query_emb = model.encode(question, normalize_embeddings=True)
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
    # in distance
    for ctx, dist in results:
        print(f" - {ctx} (distance: {dist})")
    return results  # List[Tuple[content, distance]]

# Hàm build prompt cho LLM Qwen
def build_prompt(question, contexts, history=None):
    context_text = "\n".join(f"- {ctx}" for ctx, _ in contexts)
    history_text = ""
    print(f"history: {history}")
    if history:
        # Lịch sử là list các dict dạng {"role": "user"/"assistant", "content": "..."}
        for msg in history:
            if msg["role"] == "user":
                history_text += f"Người dùng: {msg['content']}\n"
            elif msg["role"] == "assistant":
                history_text += f"Trợ lý: {msg['content']}\n"
    prompt = (
        f"Bạn là một chuyên gia pháp luật Việt Nam.\n"
        f"{history_text}\n"
        f"Câu hỏi: {question}\n"
        f"Các đoạn luật liên quan:\n{context_text}\n"
        f"Hãy trả lời đầy đủ, chính xác cho câu hỏi trên, chỉ dựa trên các đoạn luật đã cho.\n"
        f"Nếu người dùng hỏi về khả năng của bạn, vui lòng trả lời rằng bạn có thể hỗ trợ tra cứu/tư vấn lĩnh vực đó chứ không cần trả lời nội dung chi tiết.\n"
        f"Không trả lời câu hỏi không liên quan đến pháp luật.\n"
        f"Xin chào trước khi trả lời câu hỏi và sau khi trả lời xong thì hỏi bạn có cần thêm thông tin nào nữa không.\n"
    )
    return prompt

# Endpoint hỏi đáp pháp luật
@app.post("/ask", response_model=AskResponse)
def ask_law(req: AskRequest):
    transaction_id = req.transaction_id
    question = req.question.strip().lower()
    print(f"Received question: {question} with transaction_id: {transaction_id}")
    history = get_chat_history(transaction_id)
    last_question = ""
    # lấy câu hỏi gần nhất trong lịch sử
    for msg in reversed(history):
        if msg["role"] == "user":
            last_question = msg["content"]
            break
    # lọc đầu vào
    intent = classify_intent(question)
    if intent == "greeting_or_ability":
        save_chat_history(transaction_id, "user", req.question)
        answer = "Tôi có thể hỗ trợ bạn tìm kiếm và tổng hợp thông tin về pháp luật Việt Nam. Bạn hãy đặt câu hỏi pháp luật cụ thể nhé!"
        save_chat_history(transaction_id, "assistant", answer)
        return AskResponse(answer=answer, contexts=[])
    if not question or len(question) < 10:
        return AskResponse(answer="Xin chào bạn.Tôi có thể hỗ trợ bạn tìm kiếm và tổng hợp thông tin về pháp luật Việt Nam. Bạn hãy đặt câu hỏi pháp luật cụ thể nhé!", contexts=[])
    lietke = ["liệt kê", "kể tên", "cho tôi biết", "cho mình biết", "các", "những", "bao gồm"]
    # nếu 1 trong các từ trên xuất hiện trong câu hỏi thì trả lời khác
    top_k= 5
    for word in lietke:
        if word in question:
            top_k = 10
            break
    # 1. Truy vấn semantic lấy các đoạn luật liên quan
    contexts = retrieve_law_chunks(question, top_k)
    distance_threshold = 0.5  # Ngưỡng khoảng cách để lọc kết quả
    contexts = [c for c in contexts if c[1] < distance_threshold]
    if not contexts:
        # ghép câu hỏi gần nhất với câu hỏi hiện tại
        question_last = last_question + "," + question
        print(f"question after adding last question: {question_last}")
        contexts = retrieve_law_chunks(question_last, top_k)
        contexts = [c for c in contexts if c[1] < distance_threshold]
        # if not contexts:
        #     return AskResponse(answer="Xin lỗi, tôi không tìm thấy thông tin liên quan trong cơ sở dữ liệu pháp luật.bạn có muốn hỏi 1 câu hỏi khác không", contexts=[])
    prompt = build_prompt(req.question, contexts, history)

    # 3. Gửi prompt lên Qwen endpoint
    messages = [{"role": "system", "content": "Bạn là chuyên gia pháp luật Việt Nam, chỉ trả lời dựa trên các đoạn luật được cung cấp."}]
    if history:
        messages += history
    messages.append({"role": "user", "content": prompt})
    print(f"messages: {messages}")
    response = openai.ChatCompletion.create(
        model="qwen3-4b-2507",
        messages=messages,
        temperature=0.2,
        max_tokens=500,
    )
    answer = response['choices'][0]['message']['content']
    # Lưu lịch sử hội thoại
    save_chat_history(transaction_id, "user", req.question)
    save_chat_history(transaction_id, "assistant", answer)
    return AskResponse(answer=answer, contexts=[ctx for ctx, _ in contexts])
    # return AskResponse(answer=answer, contexts=[ctx for ctx, _ in contexts])

# Example root endpoint
@app.get("/")
def root():
    return {"message": "RAG pháp luật + Qwen3-4B-2507 API is running."}
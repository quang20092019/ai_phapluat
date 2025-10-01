from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import psycopg2
from pgvector.psycopg2 import register_vector
import openai

# Thiết lập endpoint LLM Qwen (OpenAI API compatible)
openai.api_base = "http://localhost:1234/v1"
openai.api_key = "EMPTY"  # Một số server không cần key, nếu cần thì thay vào

# Kết nối và load model embedding
model = SentenceTransformer("BAAI/bge-m3")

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

class AskResponse(BaseModel):
    answer: str
    contexts: list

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
    print(f"Retrieved {len(results)} relevant law chunks.")
    # in distance
    for ctx, dist in results:
        print(f" - {ctx} (distance: {dist})")
    return results  # List[Tuple[content, distance]]

# Hàm build prompt cho LLM Qwen
def build_prompt(question, contexts):
    context_text = "\n".join(f"- {ctx}" for ctx, _ in contexts)
    prompt = (
        f"Bạn là một chuyên gia pháp luật Việt Nam.\n"
        f"Câu hỏi: {question}\n"
        f"Các đoạn luật liên quan:\n{context_text}\n"
        f"Hãy trả lời đầy đủ, chính xác cho câu hỏi trên, chỉ dựa trên các đoạn luật đã cho.\n"
        f"Xin chào trước khi trả lời câu hỏi và sau khi trả lời xong thì hỏi bạn có cần thêm thông tin nào nữa không.\n"
    )
    return prompt

# Endpoint hỏi đáp pháp luật
@app.post("/ask", response_model=AskResponse)
def ask_law(req: AskRequest):
    # lọc đầu vào
    greetings = [
        "xin chào", "chào bạn", "hello", " hi ", "bạn khỏe không", "khỏe không",
        "cảm ơn", "cám ơn", "thank you", "bye", "tạm biệt","tôi muốn hỏi bạn", "cho mình hỏi", "mình muốn hỏi", "mình có thể hỏi", "tôi muốn hỏi", "cho tôi hỏi"
    ]
    q = req.question.strip().lower()
    for greeting in greetings:
        if greeting in q:
            print(greeting)
            return AskResponse(answer="Bạn vui lòng đặt câu hỏi pháp luật cụ thể, tôi sẽ hỗ trợ bạn.", contexts=[])
    if not req.question or len(req.question) < 3:
        return AskResponse(answer="Câu hỏi quá ngắn hoặc không hợp lệ.", contexts=[])
    lietke = ["liệt kê", "kể tên", "cho tôi biết", "cho mình biết", "các", "những", "bao gồm"]
    # nếu 1 trong các từ trên xuất hiện trong câu hỏi thì trả lời khác
    top_k= 5
    for word in lietke:
        if word in q:
            top_k = 10
            break
    # 1. Truy vấn semantic lấy các đoạn luật liên quan
    contexts = retrieve_law_chunks(req.question, top_k)
    distance_threshold = 0.5  # Ngưỡng khoảng cách để lọc kết quả
    contexts = [c for c in contexts if c[1] < distance_threshold]
    if not contexts:
        return AskResponse(answer="Xin lỗi, tôi không tìm thấy thông tin liên quan trong cơ sở dữ liệu pháp luật.bạn có muốn hỏi 1 câu hỏi khác không", contexts=[])
    # 2. Tạo prompt cho LLM
    prompt = build_prompt(req.question, contexts)

    # 3. Gửi prompt lên Qwen endpoint
    response = openai.ChatCompletion.create(
        model="qwen3-4b-2507",
        messages=[
            {"role": "system", "content": "Bạn là chuyên gia pháp luật Việt Nam, chỉ trả lời dựa trên các đoạn luật được cung cấp."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2,
        max_tokens=500,
    )
    answer = response['choices'][0]['message']['content']
    return AskResponse(answer=answer, contexts=[ctx for ctx, _ in contexts])
    # return AskResponse(answer=answer, contexts=[ctx for ctx, _ in contexts])

# Example root endpoint
@app.get("/")
def root():
    return {"message": "RAG pháp luật + Qwen3-4B-2507 API is running."}
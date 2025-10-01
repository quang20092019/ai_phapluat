from fastapi import FastAPI
import psycopg
from sentence_transformers import SentenceTransformer
import openai
import re

app = FastAPI()
model = SentenceTransformer('BAAI/bge-m3')

DB_URL = 'postgresql://dungnt:QuangQuan192391%40@103.82.132.127:5432/phapluat'

openai.api_key = "sk-xxx"
openai.api_base = "http://localhost:1234/v1"
LLM_MODEL = "qwen/qwen3-4b-2507"  # Đúng tên model đã tải trong LM Studio

def get_conn():
    # Tạo mới connection mỗi lần truy vấn để tránh mất kết nối khi idle
    return psycopg.connect(DB_URL)

def route(user_text: str) -> str:
    t = user_text.lower()
    if any(k in t for k in ["bao nhiêu", "đếm", "có mấy", "số lượng"]):
        return "SQL_COUNT"
    if any(k in t for k in ["lịch", "thời gian", "khai giảng", "học phí", "sessions"]):
        return "SQL_DETAIL"
    return "RAG"

def rag_search(conn, query: str, k=4):
    qv = model.encode([query], normalize_embeddings=True)[0]
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT course_id, topic, content,
                   1 - (embedding <#> %s::vector) AS cos_sim
            FROM knowledge_chunks
            ORDER BY embedding <#> %s::vector
            LIMIT %s
            """,
            (list(qv), list(qv), k)
        )
        rows = cur.fetchall()
    return rows

def clean_llm_response(text):
    # Loại bỏ nội dung trong <think>...</think> nếu có
    return re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()

def call_llm(user_text, context_snippets=None, sql_result=None):
    """
    Ghép dữ liệu vào prompt, gửi sang LLM để sinh câu trả lời tự nhiên.
    """
    # Nếu câu hỏi quá ngắn, bổ sung context để tránh lỗi
    if len(user_text.strip()) < 6:
        user_text += ". Tôi muốn được hỗ trợ thông tin về các khóa học."
    context = ""
    if sql_result:
        context += f"Kết quả truy vấn dữ liệu:\n{sql_result}\n"
    if context_snippets:
        context += f"Thông tin liên quan từ tài liệu:\n" + "\n".join(context_snippets) + "\n"
    prompt = f"""Bạn là trợ lý AI, hãy trả lời ngắn gọn, dễ hiểu cho người dùng.
Chỉ trả lời bằng tiếng Việt, không chèn thẻ <think>, không giải thích bằng tiếng Anh, không thêm thông tin ngoài dữ liệu trên.
Câu hỏi: {user_text}
{context}
Nếu người dùng chỉ nói muốn hỏi, hãy yêu cầu họ đặt câu hỏi cụ thể.
Trả lời bằng tiếng Việt, rõ ràng, không bịa thông tin ngoài dữ liệu trên.
"""
    try:
        response = openai.ChatCompletion.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "Bạn là trợ lý AI, chỉ trả lời bằng tiếng Việt, không được trả về thẻ <think> hay giải thích tiếng Anh. Nếu người dùng chưa đặt câu hỏi cụ thể, hãy yêu cầu họ hỏi rõ hơn."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=512,
            temperature=0.7
        )
        # Lọc bỏ nội dung <think> nếu có
        answer = response['choices'][0]['message']['content']
        return clean_llm_response(answer)
    except Exception as e:
        return f"Xin lỗi, hệ thống gặp lỗi: {e}"

@app.post('/ask')
def ask(payload: dict):
    q = payload.get('q','')
    path = route(q)
    sql_result = None
    rag_ctx = []

    with get_conn() as conn:
        if path == 'SQL_COUNT':
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM courses WHERE status='open'")
                sql_result = {'count_open_courses': cur.fetchone()[0]}

        elif path == 'SQL_DETAIL':
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT c.name, b.name AS branch, t.weekday, t.start_time, t.end_time
                    FROM courses c
                    JOIN branches b ON c.branch_id=b.id
                    JOIN timetables t ON t.course_id = c.id
                    WHERE c.name ILIKE %s
                    ORDER BY t.weekday, t.start_time
                    LIMIT 10
                    """, (f"%{q}%",)
                )
                rows = cur.fetchall()
                sql_result = [
                    {
                        'course': r[0], 'branch': r[1], 'weekday': r[2],
                        'start': str(r[3]), 'end': str(r[4])
                    } for r in rows
                ]

        else:  # RAG
            rows = rag_search(conn, q, k=4)
            rag_ctx = [
                f"[{r[0]}:{r[1]}] {r[2]} (score={round(r[3],3) if r[3] is not None else 'N/A'})"
                for r in rows
            ]

    # Nếu câu hỏi chỉ là mở đầu, không có thông tin cụ thể, trả về yêu cầu user hỏi rõ hơn
    if path == 'RAG' and (not q.strip() or len(q.strip()) < 10):
        answer = "Bạn vui lòng đặt câu hỏi cụ thể về khóa học hoặc thông tin bạn muốn biết để tôi hỗ trợ tốt hơn."
    else:
        answer = call_llm(q, context_snippets=rag_ctx, sql_result=sql_result)

    # return {'path': path, 'sql_result': sql_result, 'rag_ctx': rag_ctx, 'answer': answer}
    return {'Câu trả lời': answer}
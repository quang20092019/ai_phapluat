from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import psycopg2
from pgvector.psycopg2 import register_vector
import requests
import json
import os

# Thay đổi URL từ Ollama sang llama.cpp server
LLAMA_CPP_URL = "http://125.212.194.219:11434/completion"
# Không cần MODEL parameter vì llama.cpp đã load sẵn model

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
app = FastAPI(title="RAG pháp luật + LLM với llama.cpp")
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

# Tạo prompt
def create_prompt(question, context_chunks, transaction_id):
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
    return prompt

# Gửi prompt sang llama.cpp server (không stream)
def ask_llama_cpp(question, context_chunks, transaction_id):
    prompt = create_prompt(question, context_chunks, transaction_id)
    print("Prompt to llama.cpp:", prompt)
    
    # Payload cho llama.cpp server
    payload = {
        "prompt": prompt,
        "n_predict": 800,           # Số token tối đa để generate
        "temperature": 0.2,         # Thấp để đảm bảo tính chính xác pháp lý
        "top_p": 0.85,             # Hạn chế từ vựng để tránh sai lệch
        "top_k": 30,               # Giới hạn lựa chọn từ để tăng độ chính xác
        "repeat_penalty": 1.15,     # Tránh lặp lại điều luật
        "stop": ["Câu hỏi:", "Human:", "User:", "\n\n"],  # Dừng khi gặp prompt mới
        "stream": False            # Không stream response
    }
    
    try:
        response = requests.post(LLAMA_CPP_URL, json=payload, timeout=600)
        response.raise_for_status()
        result = response.json()
        return result.get("content", "Không nhận được phản hồi từ LLM.")
    except Exception as e:
        return f"Lỗi khi gọi llama.cpp: {e}"

# Generator cho stream response
# Generator cho stream response
def ask_llama_cpp_stream(question, context_chunks, transaction_id):
    prompt = create_prompt(question, context_chunks, transaction_id)
    print("Prompt to llama.cpp (stream):", prompt)
    
    payload = {
        "prompt": prompt,
        "n_predict": 800,
        "temperature": 0.2,
        "top_p": 0.85,
        "top_k": 30,
        "repeat_penalty": 1.15,
        "stop": ["Câu hỏi:", "Human:", "User:", "\n\n"],
        "stream": True
    }
    
    headers = {'Content-Type': 'application/json; charset=utf-8'}
    full_content = ""
    buffer = ""
    
    try:
        response = requests.post(LLAMA_CPP_URL, json=payload, timeout=600, stream=True, headers=headers)
        response.raise_for_status()
        response.encoding = 'utf-8'
        
        for chunk in response.iter_content(chunk_size=1024):
            if not chunk:
                continue
                
            try:
                # Decode chunk
                chunk_text = chunk.decode('utf-8')
                buffer += chunk_text
                
                # Xử lý từng dòng trong buffer
                lines = buffer.split('\n')
                buffer = lines[-1]  # Giữ lại dòng cuối chưa hoàn thành
                
                for line in lines[:-1]:
                    line = line.strip()
                    if not line:
                        continue
                    
                    try:
                        # Loại bỏ "data: " prefix nếu có
                        if line.startswith("data: "):
                            line = line[6:]
                        
                        # Kiểm tra signal kết thúc
                        if line == "[DONE]":
                            break
                        
                        # Parse JSON để lấy content
                        data_dict = json.loads(line)
                        content_value = data_dict.get("content", "")
                        
                        # Chỉ xử lý content có giá trị
                        if content_value and isinstance(content_value, str):
                            # Bỏ qua metadata không mong muốn
                            if not (content_value.startswith('{"') or 
                                   '"tokens_predicted"' in content_value or
                                   '"generation_settings"' in content_value or
                                   '"model"' in content_value):
                                
                                full_content += content_value
                                print(f"Content: '{content_value}'")
                                
                                # Yield chunk với format chuẩn cho client
                                yield f"data: {json.dumps({'content': content_value, 'type': 'chunk'}, ensure_ascii=False)}\n\n"
                        
                        # Kiểm tra stop condition
                        if data_dict.get("stop", False):
                            print("Stop signal received")
                            break
                            
                    except json.JSONDecodeError as e:
                        print(f"JSON decode error: {e}, line: '{line}'")
                        # Nếu không parse được JSON, có thể là text thuần
                        if line and not line.startswith('{'):
                            full_content += line
                            yield f"data: {json.dumps({'content': line, 'type': 'chunk'}, ensure_ascii=False)}\n\n"
                        continue
                        
            except UnicodeDecodeError as e:
                print(f"Unicode decode error: {e}")
                continue
        
        # Xử lý phần còn lại trong buffer
        if buffer.strip():
            try:
                buffer = buffer.strip()
                if buffer.startswith("data: "):
                    buffer = buffer[6:]
                if buffer and buffer != "[DONE]":
                    data_dict = json.loads(buffer)
                    content_value = data_dict.get("content", "")
                    if content_value:
                        full_content += content_value
                        yield f"data: {json.dumps({'content': content_value, 'type': 'chunk'}, ensure_ascii=False)}\n\n"
            except Exception as e:
                print(f"Buffer processing error: {e}")
        
        print(f"Full content accumulated: '{full_content}'")
        
        # Lưu vào chat history
        if full_content.strip():
            save_chat_history(transaction_id, "assistant", full_content)
            print("Saved to chat history")
        
        # Gửi signal kết thúc với toàn bộ content
        yield f"data: {json.dumps({'type': 'done', 'full_content': full_content, 'contexts': [c[0] for c in context_chunks]}, ensure_ascii=False)}\n\n"
        
    except requests.exceptions.RequestException as e:
        print(f"Request error: {e}")
        error_msg = f"Lỗi kết nối llama.cpp: {e}"
        yield f"data: {json.dumps({'type': 'error', 'error': error_msg}, ensure_ascii=False)}\n\n"
    except Exception as e:
        print(f"General error in ask_llama_cpp_stream: {e}")
        error_msg = f"Lỗi khi gọi llama.cpp stream: {e}"
        yield f"data: {json.dumps({'type': 'error', 'error': error_msg}, ensure_ascii=False)}\n\n"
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
        
        # Lưu câu hỏi và trả lời vào lịch sử chat
        save_chat_history(request.transaction_id, "user", request.question)
        save_chat_history(request.transaction_id, "assistant", greeting_response)
        
        return AskResponse(
            answer=greeting_response,
            contexts=[]
        )
        
    if any(keyword in question_lower for keyword in goodbye_keywords):
        goodbye_response = "Cảm ơn bạn đã sử dụng dịch vụ tư vấn pháp luật! Hy vọng những thông tin tôi cung cấp sẽ hữu ích cho bạn. Chúc bạn một ngày tốt lành!"
        
        # Lưu câu hỏi và trả lời vào lịch sử chat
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
    
    # Lấy lịch sử chat
    history = get_chat_history(request.transaction_id)
    
    # Gọi llama.cpp để lấy câu trả lời
    answer = ask_llama_cpp(request.question, contexts, request.transaction_id)
    print(f"Chat history for transaction {request.transaction_id}: {history}")
    
    # Lưu câu hỏi và trả lời vào lịch sử chat
    save_chat_history(request.transaction_id, "user", request.question)
    save_chat_history(request.transaction_id, "assistant", answer)

    # Trả kết quả
    return AskResponse(
        answer=answer,
        contexts=[c[0] for c in contexts]
    )

# API endpoint mới cho stream
@app.post("/ask-stream")
def ask_stream_api(request: AskRequest):
    question_lower = request.question.lower().strip()
    greeting_keywords = [
        "xin chào", "chào", "chào bạn", "xin chào bạn",
        "xin chao", "chao", "chao ban", "xin chao ban",
        "hello", "hi", "hey"
    ]
    goodbye_keywords = [
        "tạm biệt", "chào nhé", "bye", "goodbye", "tạm biệt nhé",
        "không cần", "không cần nữa", "cảm ơn", "cám ơn", "thanks",
        "thôi", "hết rồi", "xong rồi", "không còn gì",
        "tam biet", "chao nhe", "tam biet nhe", "khong can",
        "khong can nua", "cam on", "cam on ban"
    ]
    
    # Lưu câu hỏi của user
    save_chat_history(request.transaction_id, "user", request.question)
    
    # Xử lý greeting
    if any(keyword in question_lower for keyword in greeting_keywords) and len(question_lower) < 20:
        greeting_response = "Xin chào! Tôi là trợ lý tư vấn pháp luật Việt Nam. Tôi có thể giúp bạn tìm hiểu và giải đáp các vấn đề liên quan đến pháp luật. Bạn có câu hỏi gì cần tư vấn không?"
        save_chat_history(request.transaction_id, "assistant", greeting_response)
        
        def greeting_stream():
            yield f"data: {json.dumps({'type': 'done', 'content': greeting_response})}\n\n"
        
        return StreamingResponse(greeting_stream(), media_type="text/plain; charset=utf-8")
    
    # Xử lý goodbye
    if any(keyword in question_lower for keyword in goodbye_keywords):
        goodbye_response = "Cảm ơn bạn đã sử dụng dịch vụ tư vấn pháp luật! Hy vọng những thông tin tôi cung cấp sẽ hữu ích cho bạn. Chúc bạn một ngày tốt lành!"
        save_chat_history(request.transaction_id, "assistant", goodbye_response)
        
        def goodbye_stream():
            yield f"data: {json.dumps({'type': 'done', 'content': goodbye_response})}\n\n"
        
        return StreamingResponse(goodbye_stream(), media_type="text/plain; charset=utf-8")
    
    # Retrieve contexts
    contexts = retrieve_law_chunks(request.question, request.top_k)
    distance_threshold = 0.5
    contexts = [c for c in contexts if c[1] < distance_threshold]
    
    def response_stream():
        # Stream response từ llama.cpp
        for chunk in ask_llama_cpp_stream(request.question, contexts, request.transaction_id):
            yield chunk
    
    return StreamingResponse(response_stream(), media_type="text/plain; charset=utf-8")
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

def get_chat_history(transaction_id, limit=5):
    conn = get_pg_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT role, content FROM chat_history WHERE transaction_id=%s ORDER BY id DESC LIMIT %s",
        (transaction_id, limit)
    )
    results = cur.fetchall()
    # xoa phan tu dau tien
    results = results[1:]
    cur.close()
    conn.close()
    result = results[::-1]
    return result  # List[Tuple[role, content]]

# Tạo prompt
def create_prompt(question, context_chunks, transaction_id):
    context_text = "\n\n".join([f"Đoạn {i+1}: {chunk[0]}" for i, chunk in enumerate(context_chunks)])
    recent_history = get_chat_history(transaction_id, limit=4)
    history_text = ""
    if recent_history:
        history_text = "\nLịch sử gần đây:\n"
        for role, content in recent_history:
            if role == "user":
                history_text += f"Hỏi: {content}\n"
            elif role == "assistant":
                history_text += f"Đáp: {content[:50]}...\n"
        history_text += "\n"
    
    prompt = f"""Bạn là chuyên gia tư vấn pháp luật Việt Nam.

Nhiệm vụ:
- Chỉ sử dụng thông tin từ các đoạn luật được cung cấp để trả lời câu hỏi.
- Nếu đoạn luật liên quan trống hoặc không tìm thấy nội dung trả lời trong các đoạn luật này, trả lời: "Xin lỗi, tôi không tìm thấy thông tin về câu hỏi này trong các đoạn luật đã cung cấp. Vui lòng đặt câu hỏi khác liên quan đến pháp luật."
- Không tự ý suy luận, không trả lời ngoài phạm vi các đoạn luật đã cho.
- Nếu câu hỏi là dạng Có/Không (ví dụ: "2 người cùng giới được lấy nhau không?"), trả lời ngắn gọn "Có" hoặc "Không" trước, sau đó trích nguyên văn căn cứ pháp luật.
- Nếu câu hỏi là dạng yêu cầu thông tin (ví dụ: "Lệ phí đăng ký nhãn hiệu từ 01/7/2025"), chỉ liệt kê đầy đủ thông tin theo đoạn luật, không thêm "Có/Không" ở đầu.
- Nếu đoạn luật có quy định "không thừa nhận" hoặc "cấm", thì trả lời phải là "Không".
- Nếu các đoạn luật được cung cấp KHÔNG có thông tin về số hiệu điều luật, số quyết định, tên văn bản, thì tuyệt đối KHÔNG được tự chế, không được viết placeholder như "Điều X Quyết định Y" hoặc "..." dưới bất kỳ hình thức nào.
- Nếu không có căn cứ cụ thể trong đoạn luật, chỉ trả lời: "Xin lỗi, tôi không tìm thấy thông tin về câu hỏi này trong các đoạn luật đã cung cấp. Vui lòng đặt câu hỏi khác liên quan đến pháp luật."
- Khi trả lời về phí/lệ phí, phải chép lại nguyên văn từng khoản phí/lệ phí trong đoạn luật, trình bày từng dòng giống văn bản gốc.
- Nếu câu hỏi yêu cầu liệt kê tổ chức, phòng ban, bộ phận,... phải chép nguyên văn từng dòng đúng thứ tự, đúng tên như trong đoạn luật đã cho.
- Nếu người dùng hỏi về khả năng của bạn, chỉ trả lời là bạn có thể hỗ trợ tra cứu/tư vấn lĩnh vực đó mà không cần trả lời chi tiết nội dung.
- Không trả lời câu hỏi không liên quan đến pháp luật.
- Luôn bắt đầu bằng "Xin chào,".
- Kết thúc bằng "Bạn có cần thêm thông tin nào nữa không?".

Ví dụ:
Người dùng: Độ tuổi kết hôn nữ giới?
Trợ lý: Độ tuổi kết hôn đối với nữ là từ đủ 18 tuổi trở lên.
Căn cứ: Khoản 1 Điều 8 Luật Hôn nhân và Gia đình 2014: "Nam từ đủ 20 tuổi trở lên, nữ từ đủ 18 tuổi trở lên mới được kết hôn."
Bạn có cần thêm thông tin nào nữa không?

Người dùng: Nam thì sao?
Trợ lý: Độ tuổi kết hôn đối với nam là từ đủ 20 tuổi trở lên.
Căn cứ: Khoản 1 Điều 8 Luật Hôn nhân và Gia đình 2014: "Nam từ đủ 20 tuổi trở lên, nữ từ đủ 18 tuổi trở lên mới được kết hôn."
Bạn có cần thêm thông tin nào nữa không?

Người dùng: Thế ép buộc thì sao?
Trợ lý: Không. Pháp luật cấm cưỡng ép kết hôn.
Căn cứ: Khoản 1 Điều 5 Luật Hôn nhân và Gia đình 2014 quy định: "1. Cấm các hành vi sau đây: a) Cưỡng ép kết hôn, lừa dối kết hôn..."
Bạn có cần thêm thông tin nào nữa không?

Người dùng: Cơ cấu tổ chức của Cục Sở hữu trí tuệ?
Trợ lý:
Cơ cấu tổ chức của Cục Sở hữu trí tuệ gồm:
- Văn phòng Cục
- Phòng Quản lý Đăng ký
- Phòng Quản lý Giám sát
- Phòng Pháp chế
Căn cứ: Điều X Quyết định Y: "Cục Sở hữu trí tuệ gồm: ..."
Bạn có cần thêm thông tin nào nữa không?

Người dùng: Nếu đoạn luật không có thông tin thì sao?
Trợ lý: Xin lỗi, tôi không tìm thấy thông tin về câu hỏi này trong các đoạn luật đã cung cấp. Vui lòng đặt câu hỏi khác liên quan đến pháp luật.
Bạn có cần thêm thông tin nào nữa không?

{history_text}

Câu hỏi: {question}

Các đoạn luật liên quan:
{context_text}

Trả lời:
"""
    return prompt
# Gọi llama.cpp với streaming và xử lý nâng cao
def ask_llama_cpp_stream(question, context_chunks, transaction_id):
    prompt = create_prompt(question, context_chunks, transaction_id)
    print("Prompt to llama.cpp (stream):", prompt)
    
    payload = {
        "prompt": prompt,
        "n_predict": 1500,       # Tăng lên để đủ thông tin
        # "temperature": 0.1,      
        # "top_p": 0.8,           # Tăng để có nhiều lựa chọn từ hơn
        # "top_k": 30,            # Tăng để đa dạng
        # "repeat_penalty": 1.2,   # Giảm để không quá nghiêm
        # "repeat_last_n": 128,   
        # # Sửa stop conditions - chỉ giữ lại những cái thực sự cần thiết
        # "stop": ["Human:", "User:"],
        "stream": True
    }
    
    headers = {'Content-Type': 'application/json; charset=utf-8'}
    full_content = ""
    byte_buffer = b""
    text_buffer = ""
    repeat_count = 0
    should_stop = False
    
    try:
        response = requests.post(LLAMA_CPP_URL, json=payload, timeout=600, stream=True, headers=headers)
        response.raise_for_status()
        
        for chunk in response.iter_content(chunk_size=1024):
            if not chunk or should_stop:
                break
                
            # Tích lũy bytes trước khi decode
            byte_buffer += chunk
            
            try:
                decoded_text = byte_buffer.decode('utf-8')
                text_buffer += decoded_text
                byte_buffer = b""
                
            except UnicodeDecodeError as e:
                try:
                    for i in range(len(byte_buffer), 0, -1):
                        try:
                            partial_text = byte_buffer[:i].decode('utf-8')
                            text_buffer += partial_text
                            byte_buffer = byte_buffer[i:]
                            break
                        except UnicodeDecodeError:
                            continue
                except Exception:
                    print(f"Unicode decode error: {e}")
                    continue
            
            # Xử lý text_buffer thành từng dòng
            lines = text_buffer.split('\n')
            text_buffer = lines[-1]
            
            for line in lines[:-1]:
                if should_stop:
                    break
                    
                line = line.strip()
                if not line:
                    continue
                
                try:
                    if line.startswith("data: "):
                        line = line[6:]
                    
                    if line == "[DONE]":
                        print("Received [DONE] signal")
                        should_stop = True
                        break
                    
                    # Parse JSON để lấy content
                    data_dict = json.loads(line)
                    content_value = data_dict.get("content", "")
                    
                    if content_value and isinstance(content_value, str):
                        # Kiểm tra repetition - CHỈ KHI có lặp liên tiếp
                        if len(content_value.strip()) > 10:
                            # Kiểm tra 50 ký tự gần đây thay vì toàn bộ content
                            recent_content = full_content[-50:] if len(full_content) > 50 else full_content
                            if content_value.strip() in recent_content:
                                repeat_count += 1
                                if repeat_count >= 2:  # Giảm từ 3 xuống 2
                                    print(f"Recent repetition detected, stopping: '{content_value.strip()}'")
                                    should_stop = True
                                    break
                            else:
                                repeat_count = 0
                        
                        # BỎ QUA kiểm tra hallucination quá nghiêm ngặt
                        # Chỉ kiểm tra những pattern rất rõ ràng
                        obvious_hallucination = [
                            "dựa vào những nguồn tài liệu", "chúng ta có thể xác nhận",
                            "dưới đây là danh sách", "để tham khảo",
                            "hướng dẫn về cách giải quyết cho việc"  # Pattern mới phát hiện
                        ]
                        
                        is_obvious_hallucination = any(pattern in content_value.lower() for pattern in obvious_hallucination)
                        
                        if is_obvious_hallucination:
                            print(f"Detected obvious hallucination, skipping: '{content_value}'")
                            continue
                        
                        # Kiểm tra end phrases - CHỈ khi thực sự kết thúc
                        if content_value.strip().endswith("không?"):
                            full_content += content_value
                            yield f"data: {json.dumps({'content': content_value, 'type': 'chunk'}, ensure_ascii=False)}\n\n"
                            print("Detected proper ending, stopping")
                            should_stop = True
                            break
                        
                        # Kiểm tra độ dài - TĂNG giới hạn
                        # if len(full_content) > 2000:  # Tăng từ 1000 lên 2000
                        #     print(f"Content length limit reached ({len(full_content)}), adding ending")
                        #     full_content += content_value
                        #     yield f"data: {json.dumps({'content': content_value, 'type': 'chunk'}, ensure_ascii=False)}\n\n"
                            
                        #     # Thêm ending
                        #     ending = " Bạn có cần thêm thông tin nào nữa không?"
                        #     full_content += ending
                        #     yield f"data: {json.dumps({'content': ending, 'type': 'chunk'}, ensure_ascii=False)}\n\n"
                        #     should_stop = True
                        #     break
                        
                        # Kiểm tra metadata
                        if not (content_value.strip().startswith('{"') or 
                               '"tokens_predicted"' in content_value or
                               '"generation_settings"' in content_value or
                               '"model"' in content_value or
                               content_value.strip().startswith('{"index"')):
                            
                            if not any(ord(c) > 65535 for c in content_value):
                                full_content += content_value
                                # kiểm tra xem full_content cớ chứa ending chưa
                                if "không?" in full_content.lower():
                                    should_stop = True
                                    yield f"data: {json.dumps({'content': content_value, 'type': 'chunk'}, ensure_ascii=False)}\n\n"
                                    break
                                else:
                                    yield f"data: {json.dumps({'content': content_value, 'type': 'chunk'}, ensure_ascii=False)}\n\n"
                            else:
                                print(f"Skipping invalid content: '{content_value}'")
                    
                    # Kiểm tra stop condition - CHỈ khi thực sự cần dừng
                    if data_dict.get("stop", False):
                        print(f"Stop signal received. Content length: {len(full_content)}")
                        # CHỈ thêm ending nếu content đủ dài và chưa có ending
                        if (len(full_content) > 100 and 
                            "bạn có cần thêm thông tin" not in full_content.lower()):
                            ending = " Bạn có cần thêm thông tin nào nữa không?"
                            full_content += ending
                            yield f"data: {json.dumps({'content': ending, 'type': 'chunk'}, ensure_ascii=False)}\n\n"
                        should_stop = True
                        break
                        
                except json.JSONDecodeError as e:
                    print(f"JSON decode error: {e}, line: '{line}'")
                    # Xử lý text thuần
                    if line and not line.startswith('{') and len(line.strip()) > 0:
                        if not any(ord(c) > 65535 for c in line):
                            full_content += line + " "
                            yield f"data: {json.dumps({'content': line + ' ', 'type': 'chunk'}, ensure_ascii=False)}\n\n"
                    continue
        
        # Xử lý buffer còn lại
        if byte_buffer and not should_stop:
            try:
                remaining_text = byte_buffer.decode('utf-8', errors='ignore')
                if remaining_text.strip():
                    text_buffer += remaining_text
            except:
                pass
        
        if text_buffer.strip() and not should_stop:
            try:
                if text_buffer.startswith("data: "):
                    text_buffer = text_buffer[6:]
                if text_buffer.strip() and text_buffer.strip() != "[DONE]":
                    data_dict = json.loads(text_buffer)
                    content_value = data_dict.get("content", "")
                    if content_value and not any(ord(c) > 65535 for c in content_value):
                        full_content += content_value
                        yield f"data: {json.dumps({'content': content_value, 'type': 'chunk'}, ensure_ascii=False)}\n\n"
            except:
                pass
        
        print(f"Final accumulated content: '{full_content}'")
        
        # Lưu vào chat history
        if full_content.strip():
            save_chat_history(transaction_id, "assistant", full_content)
            print("Saved to chat history")
        
        # Gửi signal kết thúc
        yield f"data: {json.dumps({'type': 'done', 'full_content': full_content, 'contexts': [c[0] for c in context_chunks]}, ensure_ascii=False)}\n\n"
        
    except requests.exceptions.RequestException as e:
        print(f"Request error: {e}")
        error_msg = f"Lỗi kết nối llama.cpp: {e}"
        yield f"data: {json.dumps({'type': 'error', 'error': error_msg}, ensure_ascii=False)}\n\n"
    except Exception as e:
        print(f"General error in ask_llama_cpp_stream: {e}")
        error_msg = f"Lỗi khi gọi llama.cpp stream: {e}"
        yield f"data: {json.dumps({'type': 'error', 'error': error_msg}, ensure_ascii=False)}\n\n"
# API endpoint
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
# -*- coding: utf-8 -*-
from sentence_transformers import SentenceTransformer
import psycopg2
from pgvector.psycopg2 import register_vector

# 1. Khởi tạo model BGE-M3 (đa ngôn ngữ)
model = SentenceTransformer("BAAI/bge-m3")

# 2. Kết nối PostgreSQL
conn = psycopg2.connect(
    dbname="phapluat",
    user="dungnt",
    password="QuangQuan192391@",
    host="103.82.132.127",
    port=5432
)
register_vector(conn)
cur = conn.cursor()

# 3. Dữ liệu pháp luật mẫu (bạn thay/đọc từ file cũng được)
chunks = [
    "Hôn nhân là gì? Hôn nhân dựa trên cơ sở nào?:\n1. Hôn nhân là gì?\nTheo khoản 1 Điều 3 Luật Hôn nhân và gia đình 2014, hôn nhân là quan hệ giữa vợ và chồng sau khi kết hôn.",
    "Hôn nhân là gì? Hôn nhân dựa trên cơ sở nào?:\n2. Hôn nhân dựa trên cơ sở nào?\nTheo Điều 2 Luật Hôn nhân và gia đình 2014, những nguyên tắc cơ bản của chế độ hôn nhân và gia đình bao gồm:\n- Hôn nhân tự nguyện, tiến bộ, một vợ một chồng, vợ chồng bình đẳng.\n- Hôn nhân giữa các dân tộc, tôn giáo, giữa người có và không có tín ngưỡng, giữa công dân Việt Nam với người nước ngoài được tôn trọng, pháp luật bảo vệ.\n- Xây dựng gia đình ấm no, tiến bộ, hạnh phúc; các thành viên gia đình có nghĩa vụ tôn trọng, quan tâm, chăm sóc, giúp đỡ nhau; không phân biệt đối xử giữa các con.\n- Nhà nước, xã hội, gia đình có trách nhiệm bảo vệ, hỗ trợ trẻ em, người cao tuổi, người khuyết tật thực hiện các quyền về hôn nhân và gia đình; giúp đỡ các bà mẹ thực hiện chức năng người mẹ; thực hiện kế hoạch hóa gia đình.\n- Kế thừa, phát huy truyền thống văn hóa, đạo đức tốt đẹp của dân tộc Việt Nam về hôn nhân và gia đình.",
    "Hôn nhân là gì? Hôn nhân dựa trên cơ sở nào?:\n3. Điều kiện công nhận hôn nhân hợp pháp\nNam, nữ kết hôn với nhau phải tuân theo các điều kiện sau đây (Điều 8 Luật HN&GĐ 2014):\n- Nam từ đủ 20 tuổi, nữ từ đủ 18 tuổi trở lên;\n- Tự nguyện quyết định kết hôn;\n- Không bị mất năng lực hành vi dân sự;\n- Không thuộc các trường hợp cấm kết hôn như: kết hôn giả tạo, tảo hôn, cưỡng ép, đang có vợ/chồng mà kết hôn với người khác, kết hôn giữa những người cùng dòng máu trực hệ, cha mẹ nuôi với con nuôi, v.v.\nNhà nước không thừa nhận hôn nhân giữa những người cùng giới tính.",
    "Hôn nhân là gì? Hôn nhân dựa trên cơ sở nào?:\n4. Các trường hợp chấm dứt hôn nhân\nCó 2 trường hợp:\n(1) Chấm dứt hôn nhân do ly hôn (Mục 1 Chương IV Luật HN&GĐ 2014):\n- Thuận tình ly hôn: vợ chồng cùng yêu cầu, tự nguyện, đã thỏa thuận chia tài sản, nuôi con; nếu không thỏa thuận được hoặc không bảo đảm quyền lợi thì Tòa án giải quyết.\n- Ly hôn theo yêu cầu một bên: vợ/chồng yêu cầu, hòa giải không thành, có căn cứ về bạo lực gia đình hoặc vi phạm nghiêm trọng nghĩa vụ làm hôn nhân trầm trọng, không thể kéo dài, mục đích hôn nhân không đạt được; hoặc khi vợ/chồng bị tuyên bố mất tích; hoặc theo yêu cầu quy định tại khoản 2 Điều 51 Luật HN&GĐ 2014.\nQuan hệ hôn nhân chấm dứt từ ngày bản án, quyết định ly hôn có hiệu lực pháp luật.\n(2) Chấm dứt hôn nhân do vợ hoặc chồng chết hoặc bị Tòa án tuyên bố là đã chết (Mục 2 Chương IV Luật HN&GĐ 2014).\nHôn nhân chấm dứt từ thời điểm vợ/chồng chết hoặc theo ngày chết ghi trong bản án/quyết định của Tòa án."
]

# 4. Hàm sinh embedding và insert vào bảng
try:
    for i, content in enumerate(chunks, 1):
        print(f"Processing chunk {i}/{len(chunks)}...")
        
        # Sinh embedding (chuẩn hóa vector luôn)
        embedding = model.encode(content, normalize_embeddings=True)
        embedding = embedding.tolist()  # Để pgvector nhận đúng dạng
        
        # Insert vào bảng law_chunks
        cur.execute(
            "INSERT INTO law_chunks (content, embedding) VALUES (%s, %s)",
            (content, embedding)
        )
        print(f"✓ Inserted chunk {i}")

    # 5. Commit thay đổi
    conn.commit()
    print(f"\n✅ Đã insert thành công {len(chunks)} chunks vào law_chunks!")
    
except Exception as e:
    print(f"❌ Lỗi: {e}")
    conn.rollback()
finally:
    cur.close()
    conn.close()
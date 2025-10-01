from sentence_transformers import SentenceTransformer
import psycopg2
from pgvector.psycopg2 import register_vector

model = SentenceTransformer("BAAI/bge-m3")
conn = psycopg2.connect(
    dbname="phapluat",
    user="dungnt",
    password="QuangQuan192391@",
    host="103.82.132.127",
    port=5432
)
register_vector(conn)
cur = conn.cursor()

query = "?"
query_emb = model.encode(query, normalize_embeddings=True)  # Không dùng .tolist()
top_k = 3

cur.execute(
    """
    SELECT content, embedding <=> %s AS distance
    FROM law_chunks
    ORDER BY embedding <=> %s
    LIMIT %s
    """,
    (query_emb, query_emb, top_k)
)
for content, distance in cur.fetchall():
    print(content, distance)
cur.close()
conn.close()
from bs4 import BeautifulSoup
with open("document_detail.txt", "r", encoding="utf-8") as f:
    content = f.read()
# đây là dạng file html cần tách thẻ html

soup = BeautifulSoup(content, 'html.parser')
# Lấy nội dung thẻ có name : loai_1_name
tag = soup.find(attrs={"name": "loai_1_name"})
if tag:
    text = tag.get_text(separator=" ", strip=True)
    tieude = text.replace('\n', ' ').replace('\r', ' ')
    print(tieude)
else:
    print("Không tìm thấy thẻ có name='loai_1_name'")
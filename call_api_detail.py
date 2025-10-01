import requests
import json
url = "https://apimobile.thuvienphapluat.vn/Document/GetDocumentDetail?LawID=673734&language=&token="
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/",
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "Referer": "https://m.thuvienphapluat.vn/",
    "X-Requested-With": "XMLHttpRequest"
}
response = requests.get(url, headers=headers)
if response.status_code == 200:
    data = response.json()
    print("✅ Dữ liệu JSON đã được tải:")
    content = data.get("ContentVN", "")
    # ghi content ra file
    with open("document_detail1.txt", "w", encoding="utf-8") as f:
        f.write(content)
    print(content)
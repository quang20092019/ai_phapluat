from seleniumwire import webdriver
import gzip
import json
import time

# Khởi tạo driver với options
options = webdriver.ChromeOptions()
options.add_argument('--headless')  # Chạy ngầm (optional)
options.add_argument('--no-sandbox')
options.add_argument('--disable-dev-shm-usage')

driver = webdriver.Chrome(options=options)

try:
    print("🔍 Đang tải trang...")
    driver.get('https://m.thuvienphapluat.vn/van-ban/Vi-pham-hanh-chinh/Nghi-dinh-xu-phat-vi-pham-hanh-chinh-trong-linh-vuc-lam-nghiep-673734.aspx')
    print("📡 Đang phân tích các requests...")
    for request in driver.requests:
        if request.response:
            url = request.url
            if "https://apimobile.thuvienphapluat.vn/Document/GetDocumentDetail" in url :
                print(f"🔗 Tìm thấy request: {url}")
except Exception as e:
    print(f"❌ Lỗi chung: {e}")
finally:
    print("🔚 Đóng driver...")
    driver.quit()
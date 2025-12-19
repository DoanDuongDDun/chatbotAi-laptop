import pandas as pd
from datasets import load_dataset

def process_hf_data():
    print("⏳ Đang tải dữ liệu từ Hugging Face...")
    try:
        ds = load_dataset("Ammok/laptop_price_prediction")
        df = ds['train'].to_pandas()
        
        # --- BƯỚC SỬA LỖI QUAN TRỌNG ---
        # Xóa các khoảng trắng thừa ở tên cột (Ví dụ: "Storage " -> "Storage")
        df.columns = df.columns.str.strip()
        
        print(f"✅ Đã tải được {len(df)} dòng dữ liệu.")
        print("Danh sách cột thực tế:", df.columns.tolist()) # In ra để kiểm tra
    except Exception as e:
        print(f"❌ Lỗi tải dữ liệu: {e}")
        return

    print("⏳ Đang xử lý dữ liệu...")

    new_data = []
    
    # Thống kê số dòng lỗi
    error_count = 0

    for index, row in df.iterrows():
        try:
            # 1. Xử lý Giá (Price)
            price_raw = float(row['Price'])
            
            # Logic đoán đơn vị tiền tệ
            if price_raw < 10000: 
                price_vnd = int(price_raw * 27000) 
            else:
                price_vnd = int(price_raw)
                
            price_str = "{:,.0f}".format(price_vnd).replace(",", ".")

            # 2. Xử lý Tên máy
            full_name = f"{row['Manufacturer']} {row['Model Name']}"

            # 3. Gộp cấu hình (Specs)
            # Kiểm tra kỹ tên cột trước khi gọi
            cpu = row['CPU'] if 'CPU' in row else row.get('Cpu', 'N/A')
            ram = row['RAM'] if 'RAM' in row else row.get('Ram', 'N/A')
            
            # Xử lý cột Storage (Nguyên nhân gây lỗi cũ)
            storage = row.get('Storage', row.get('Hard Disk', 'SSD')) # Thử tìm các tên khác nếu Storage thiếu
            
            gpu = row['GPU'] if 'GPU' in row else row.get('Gpu', 'N/A')
            
            specs = f"CPU: {cpu}, RAM: {ram}, Ổ cứng: {storage}, GPU: {gpu}"

            # 4. Tạo mô tả
            screen_size = row.get('Screen Size', '15.6"')
            screen_res = row.get('Screen', 'Full HD')
            weight = row.get('Weight', '2kg')
            os = row.get('Operating System', 'Windows')
            
            desc = (
                f"Laptop {full_name} thuộc phân khúc {row.get('Category', 'Laptop')}. "
                f"Màn hình {screen_size} ({screen_res}). "
                f"Trọng lượng {weight}. Hệ điều hành {os}. "
                f"Cấu hình chi tiết: {specs}."
            )

            new_data.append({
                "id": f"lap_{index}",
                "name": full_name,
                "specs": specs,
                "price": price_vnd,
                "desc": desc,
                "full_info": f"Tên: {full_name}. Cấu hình: {specs}. Giá: {price_str} VNĐ. Mô tả: {desc}",
                "image_url": "https://cdn-icons-png.flaticon.com/512/428/428001.png"
            })
            
        except KeyError as e:
            # Chỉ in lỗi dòng đầu tiên để đỡ rối mắt
            if error_count == 0:
                print(f"⚠️ Lỗi cấu trúc cột tại dòng {index}: Thiếu cột {e}")
            error_count += 1
            continue

    if new_data:
        new_df = pd.DataFrame(new_data)
        new_df.to_csv("laptop_data.csv", index=False, encoding='utf-8')
        print(f"🎉 HOÀN THÀNH! Đã xử lý thành công {len(new_data)} sản phẩm.")
        if error_count > 0:
            print(f"(Đã bỏ qua {error_count} dòng lỗi).")
    else:
        print("❌ Vẫn không tạo được dữ liệu. Hãy chụp ảnh màn hình dòng 'Danh sách cột thực tế' gửi mình.")

if __name__ == "__main__":
    process_hf_data()
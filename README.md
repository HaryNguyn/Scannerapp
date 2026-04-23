# Ứng Dụng Quét Tài Liệu & Nhận Dạng Chữ (Scanner & OCR)

Đây là ứng dụng máy tính hỗ trợ quét, căn chỉnh, cắt tài liệu tự động từ hình ảnh (như ảnh chụp từ điện thoại) và trích xuất nội dung văn bản (OCR) tích hợp công nghệ AI (PaddleOCR + VietOCR).

## Tính năng chính
1. **Tự động Phát hiện & Cắt tài liệu**: 
   Sử dụng thuật toán nhận diện biên dạng của OpenCV để tìm 4 góc giấy. Sau đó dùng biến đổi phối cảnh (Perspective Transform) để nắn thẳng tờ giấy vuông vức trở lại.
2. **Chỉnh sửa hình ảnh**: 
   Cung cấp thanh trượt điều chỉnh Độ sáng, Độ tương phản và các nút xoay ảnh 90 độ (Đảo chiều trái/phải).
3. **Lưu trữ tự động**: 
   Lưu lại các bức ảnh tài liệu đã qua chỉnh sửa vào ổ cứng một cách có hệ thống.
4. **Trích xuất Văn bản (OCR)**: 
   Nhận diện mặt chữ trên bức ảnh đã cắt (hỗ trợ Tiếng Việt với độ ráp nối chính xác cao) và xuất ra dưới dạng văn bản (Text) cho phép sao chép nhanh chóng.

## Hướng dẫn sử dụng App

### 1. Khởi chạy Ứng dụng
Ứng dụng sử dụng kích hoạt môi trường ảo `ocr_env_clean` đã được cài đầy đủ thư viện. 
Mở Terminal / PowerShell tại thư mục gốc của dự án (`ORC`) và chạy lệnh sau:

```powershell
& ".\ocr_env_clean\Scripts\python.exe" "main_ui.py"

### 2. Các thao tác trên Giao diện
* **Tải ảnh lên**: Nhấn nút `Tải ảnh lên` để chọn một bức ảnh chụp tài liệu, sách, giấy tờ, hóa đơn, menu, v.v. từ máy tính của bạn.
* **Tự động Quét & Cắt**: Nhấn nút màu xanh dương để phần mềm tự động khoanh vùng tài liệu và kéo phẳng bề mặt giấy.
* **Tinh chỉnh nét chữ**: Kéo thanh trượt `Độ sáng` hoặc `Độ tương phản` để làm rõ nền giấy và nét mực trước khi chạy AI đọc chữ (rất hữu ích với ảnh chụp thiếu sáng). Nút xoay giúp sửa các ảnh bị chụp quay ngang.
* **Lưu tài liệu**: Nhấn nút màu cam để lưu phiên bản ảnh đã cắt/chỉnh sửa vào thư mục `data/scanned/saved_docs/`.
* **Trích xuất Văn bản (OCR)**: Nhấn nút màu tím. Phần mềm sẽ chạy mô hình AI nhận diện toàn bộ chữ viết có trên phần tài liệu vừa hiển thị.
    * Quá trình OCR có thể mất khoảng vài giây đến vài chục giây tùy vào độ dài của tài liệu.
    * *Lưu ý: Không cần bấm lưu ảnh trước, hệ thống sẽ tự sinh ra file tạm để chạy OCR bảo đảm sự liền mạch.*
    * Khi chạy xong, kết quả text sẽ bung ra ở một cửa sổ popup. Bạn có thể ấn `Sao chép toàn bộ` để dán vào Word/Excel. File gốc có thể tìm thấy ở `output.txt` ngay trong thư mục app.

## Cấu trúc thư mục thuật toán
* `main_ui.py`: Chứa mã nguồn của giao diện cửa sổ ứng dụng (Tkinter).
* `untitled11.py`: Thư viện xử lý hình ảnh cốt lõi (Xử lý ảnh bằng OpenCV, Canny Edge, Perspective transform).
* `QA/extract_text.py`: Module đóng gói các AI tiên tiến PaddleOCR và VietOCR chuyên dành để đọc Text Tiếng Việt.
* `output.txt`: Tệp lưu tạm kết quả text sau khi hoàn tất OCR.
* `data/scanned/saved_docs/`: Thư mục chứa các ảnh scan đã được lưu cố định.
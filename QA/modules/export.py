import fitz  # PyMuPDF

def save_text_to_pdf(text, output_path):
    """Chuyển đổi text thuần thành file PDF đơn giản."""
    try:
        doc = fitz.open()
        page = doc.new_page()
        # Chèn văn bản vào vị trí (50, 50)
        page.insert_text((50, 50), text, fontname="helv", fontsize=11)
        doc.save(output_path)
        doc.close()
        return True
    except Exception as e:
        print(f" Lỗi xuất PDF: {e}")
        return False
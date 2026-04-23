import os
import sys
import logging
import argparse
import gc
import re

import numpy as np
import cv2
from PIL import Image

os.environ['FLAGS_allocator_strategy'] = 'auto_growth'
logging.getLogger("ppocr").setLevel(logging.ERROR)

try:
    import paddle
    from paddleocr import PaddleOCR, PPStructure
    from vietocr.tool.predictor import Predictor
    from vietocr.tool.config import Cfg
    # from modules.preprocess import preprocess, pdf_to_image
except ImportError as e:
    print(f" Thiếu thư viện: {e}")
    sys.exit(1)



# INIT MODEL

def init_models(beamsearch=False):
    print(f" Device: {'cpu'}")
    ocr = PaddleOCR(use_angle_cls=True, use_gpu=False, lang='en', det_db_thresh=0.3, det_db_box_thresh=0.5)
    viet_cfg = Cfg.load_config_from_name('vgg_transformer')
    viet_cfg['cnn']['pretrained'] = False
    viet_cfg['predictor']['beamsearch'] = beamsearch
    viet_cfg['device'] = 'cpu'
    vietocr = Predictor(viet_cfg)
    layout = PPStructure(show_log=False, lang='en', layout=True, table=True, ocr=True, use_gpu=False)
    return ocr, vietocr, layout



# CROP & SORT & PROCESS

def crop_box(img, box, padding=2):
    pts = np.array(box, dtype=np.float32)
    width  = int(max(np.linalg.norm(pts[1] - pts[0]), np.linalg.norm(pts[2] - pts[3])))
    height = int(max(np.linalg.norm(pts[3] - pts[0]), np.linalg.norm(pts[2] - pts[1])))
    if width < 4 or height < 4: return None
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts, dst)
    warped = cv2.warpPerspective(img, M, (width, height), borderMode=cv2.BORDER_REPLICATE)
    warped = cv2.copyMakeBorder(warped, padding, padding, padding, padding, cv2.BORDER_REPLICATE)
    return warped

def sort_boxes(boxes):
    """
    Sort boxes theo thứ tự đọc tự nhiên:
    - Group các box cùng hàng (Y_center gần nhau)
    - Trong mỗi hàng sort theo X từ trái sang phải
    - Các hàng sort theo Y từ trên xuống dưới
    → Đảm bảo A luôn trước B trước C trước D
    """
    if not boxes:
        return []

    def y_center(box):
        ys = [p[1] for p in box]
        return (min(ys) + max(ys)) / 2

    def x_left(box):
        return min(p[0] for p in box)

    def box_height(box):
        ys = [p[1] for p in box]
        return max(ys) - min(ys)

    # Sort sơ bộ theo Y
    boxes = sorted(boxes, key=y_center)

    rows = []
    cur_row = [boxes[0]]

    for b in boxes[1:]:
        prev_yc = y_center(cur_row[-1])
        curr_yc = y_center(b)
        h = box_height(cur_row[-1])

        # Threshold: nếu Y chênh < 50% chiều cao box → cùng hàng
        threshold = max(h * 0.5, 8)

        if abs(curr_yc - prev_yc) <= threshold:
            cur_row.append(b)
        else:
            rows.append(cur_row)
            cur_row = [b]
    rows.append(cur_row)

    # Trong mỗi hàng sort theo X từ trái sang phải
    sorted_boxes = []
    for row in rows:
        sorted_boxes.extend(sorted(row, key=x_left))

    return sorted_boxes

def postprocess_vietnamese(text):
    fixes = [
        (r'\s+([,\.;:?!])',    r'\1'),      
        (r'([,\.;:?!])([^\s\d])', r'\1 \2'), 
        (r'[ \t]{2,}',         ' '),         
        (r'^\s+',              ''),
    ]
    for pattern, repl in fixes:
        text = re.sub(pattern, repl, text)
    return text.strip()

def process_image_with_layout(paddle_ocr, vietocr, layout_engine, img_path):
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        print(f"    Không đọc được: {img_path}")
        return "", [], []

    det_result = paddle_ocr.ocr(img_bgr, rec=False, cls=False)
    tables = []
    layout_info = []
    output_lines = []

    if det_result and det_result[0]:
        boxes = det_result[0]
        print(f"  Detected {len(boxes)} text boxes")

        def y_center(box):
            ys = [p[1] for p in box]
            return (min(ys) + max(ys)) / 2

        def x_left(box):
            return min(p[0] for p in box)

        def box_height(box):
            ys = [p[1] for p in box]
            return max(ys) - min(ys)

        boxes = sorted(boxes, key=y_center)

        rows = []
        if boxes:
            cur_row = [boxes[0]]
            for b in boxes[1:]:
                prev_yc = y_center(cur_row[-1])
                curr_yc = y_center(b)
                h = max(box_height(cur_row[-1]), box_height(b))
                # Threshold to be on same line: 30% of max height
                threshold = max(h * 0.3, 6)

                if abs(curr_yc - prev_yc) <= threshold:
                    cur_row.append(b)
                else:
                    rows.append(cur_row)
                    cur_row = [b]
            rows.append(cur_row)

        for row in rows:
            row = sorted(row, key=x_left)
            row_text = ""
            prev_x_right = 0
            
            for box in row:
                crop_bgr = crop_box(img_bgr, box)
                if crop_bgr is None: continue
                
                pil_img = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
                try:
                    res_temp = vietocr.predict(pil_img)
                    if res_temp:
                        text_item = postprocess_vietnamese(res_temp)
                        x_curr = x_left(box)
                        
                        scale = 10 # Character width scale factor, can adjust 
                        
                        if prev_x_right > 0 and x_curr > prev_x_right:
                            gap = x_curr - prev_x_right
                            spaces = int(gap / scale)
                            if spaces > 0:
                                row_text += " " * min(spaces, 30) # Capping maximum spaces
                            else:
                                row_text += " "
                        
                        row_text += text_item
                        
                        # Update prev_x_right
                        xs = [p[0] for p in box]
                        prev_x_right = max(xs)
                except Exception as e:
                    pass
            
            output_lines.append(row_text)
                
    if layout_engine:
        try:
            res_layout = layout_engine(img_bgr)
            for region in res_layout:
                if region['type'] == 'table':
                    tables.append(region['res']['html'])
        except: pass

    final_text = "\n".join(output_lines)
    return final_text, layout_info, tables


# FORMAT OUTPUT THEO LAYOUT ĐỀ THI


def format_exam_layout(texts, layout_info, tables, page_num):
    """
    Tái cấu trúc text OCR thành layout đề thi chuẩn:
      - Header 2 cột
      - Thông tin thí sinh
      - Part N: ... (tiêu đề phần)
      - Câu hỏi + đáp án A B C D căn 4 cột
      - Tables + footer
    """
    raw = "\n".join(texts)
    lines_raw = [l.strip() for l in raw.splitlines() if l.strip()]
    out = []

    # ── Patterns ──────────────────────────────────────────────
    part_re   = re.compile(r'^(Part\s*\d+\b)', re.IGNORECASE)
    q_re      = re.compile(r'^(\d{1,2})[.\)]\s+(.+)')
    opt_re    = re.compile(r'^([A-D])[.\)]\s*(.+)')
    ho_re     = re.compile(r'H[oọ].*t[eê]n.*th[ií].*sinh', re.IGNORECASE)
    sbd_re    = re.compile(r'S[oố].*b[aá]o.*danh', re.IGNORECASE)
    header_kw = {"SỞ GIÁO DỤC", "KỲ THI", "BÌNH ĐỊNH", "NĂM HỌC",
                 "MÔN THI", "ĐỀ CHÍNH THỨC", "NGÀY THI", "THỜI GIAN"}

    COL = 22   # độ rộng mỗi cột đáp án

    def is_header(line):
        u = line.upper()
        return any(kw in u for kw in header_kw)

    # ── 1. Tách header / body ──────────────────────────────────
    header_lines = []
    body_start   = 0
    for i, line in enumerate(lines_raw):
        if is_header(line):
            header_lines.append(line)
            body_start = i + 1
        elif header_lines:       # header block kết thúc khi gặp dòng lạ
            body_start = i
            break

    body_lines = lines_raw[body_start:]

    # ── 2. In header dạng bảng 2 cột ──────────────────────────
    if header_lines:
        left_kw  = {"SỞ GIÁO DỤC", "BÌNH ĐỊNH", "ĐỀ CHÍNH THỨC", "(ĐỀ THI"}
        left_h   = [l for l in header_lines if any(k in l.upper() for k in left_kw)]
        right_h  = [l for l in header_lines if l not in left_h]
        W = 38
        sep = "+" + "-"*W + "+" + "-"*W + "+"
        out.append(sep)
        for i in range(max(len(left_h), len(right_h), 1)):
            lc = (left_h[i]  if i < len(left_h)  else "").center(W)
            rc = (right_h[i] if i < len(right_h) else "").center(W)
            out.append(f"|{lc}|{rc}|")
        out.append(sep)
        out.append("")

    # ── 3. Thông tin thí sinh ─────────────────────────────────
    for line in body_lines:
        if ho_re.search(line):
            out.append(f"Họ, tên thí sinh: {'.' * 50}")
        elif sbd_re.search(line):
            out.append(f"Số báo danh: {'.' * 50}")
            out.append("")

    # ── 4. Parse Part / câu hỏi / đáp án ─────────────────────
    current_q    = None   # text câu hỏi hiện tại
    current_opts = {}     # {letter: text}  e.g. {'A': 'rained', 'B': 'will rain'}
    in_part      = False

    def flush_q():
        """In câu hỏi + đáp án đúng thứ tự A B C D."""
        nonlocal current_q, current_opts
        if current_q:
            out.append(f"  {current_q}")
            if current_opts:
                row = []
                for letter in ["A", "B", "C", "D"]:
                    if letter in current_opts:
                        cell = f"{letter}. {current_opts[letter]}"
                        row.append(cell.ljust(COL))
                if row:
                    out.append("    " + "".join(row))
            out.append("")
        current_q    = None
        current_opts = {}

    for line in body_lines:
        # Bỏ qua dòng họ tên / số báo danh (đã xử lý trên)
        if ho_re.search(line) or sbd_re.search(line):
            continue

        # Part title
        pm = part_re.match(line)
        if pm:
            flush_q()
            out.append("─" * 72)
            out.append(line)
            out.append("─" * 72)
            in_part = True
            continue

        # Câu hỏi mới
        qm = q_re.match(line)
        if qm:
            flush_q()
            current_q    = line
            current_opts = {}
            continue

        # Đáp án (A/B/C/D)
        om = opt_re.match(line)
        if om and current_q is not None:
            letter = om.group(1)
            text   = om.group(2).strip()
            current_opts[letter] = text
            continue

        # Dòng thường (đoạn text quảng cáo, hội thoại...)
        if in_part and current_q is None:
            out.append(f"  {line}")

    flush_q()

    # ── 5. Tables ─────────────────────────────────────────────
    if tables:
        out.append("═" * 72)
        out.append("TABLES")
        out.append("═" * 72)
        for t in tables:
            out.append(t)

    # ── 6. Footer ─────────────────────────────────────────────
    out.append("")
    out.append("TAILIEUDIEUKY © 2025 | NHẤN ĐỂ DONATE!".center(72))
    out.append(f"Trang {page_num}".center(72))

    return "\n".join(out)



# RUN FOLDER 


def run(folder, paddle_ocr, vietocr, layout):
    files = sorted([f for f in os.listdir(folder) if f.endswith(".png")])

    if not files:
        print(" Không có ảnh để xử lý")
        return ""

    all_pages = []

    for i, f in enumerate(files, 1):
        path = os.path.join(folder, f)
        print(f"\n [{i}/{len(files)}] {f}")

        out_txt, layout_info, tables = process_image_with_layout(paddle_ocr, vietocr, layout, path)

        # ── Kế thừa trực tiếp đoạn text layout gốc ──
        all_pages.append(out_txt)

        # ── Lưu table HTML riêng (giữ nguyên) ──
        for idx, t in enumerate(tables):
            out_name = f"table_page{i}_{idx}.html"
            with open(out_name, "w", encoding="utf-8") as fh:
                fh.write(t)
            print(f"   Table saved: {out_name}")

        gc.collect()

    separator = "\n" + "═" * 70 + "\n"
    return separator.join(all_pages)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", help="Đường dẫn đến ảnh cần đọc OCR")
    parser.add_argument("-o", "--output", default="output.txt", help="Tệp đầu ra")
    args = parser.parse_args()

    ocr, vietocr, layout = init_models()
    
    if os.path.isfile(args.input_path):
        out_txt, layout_info, tables = process_image_with_layout(ocr, vietocr, layout, args.input_path)
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(out_txt)
        print(f" Đã lưu kết quả vào {args.output}")
    elif os.path.isdir(args.input_path):
        out_txt = run(args.input_path, ocr, vietocr, layout)
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(out_txt)
        print(f" Đã lưu kết quả vào {args.output}")
    else:
        print(" Đầu vào không hợp lệ!")

import cv2
import numpy as np
from scipy.ndimage import rotate as nd_rotate
import fitz

# ═══════════════════════════════════════
# DESKEW
# ═══════════════════════════════════════

def _find_score(arr, angle):
    data = nd_rotate(arr, angle, reshape=False, order=0)
    hist = np.sum(data, axis=1)
    return np.sum((hist[1:] - hist[:-1]) ** 2)

def detect_major_rotation(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    rotations = {
        0: binary,
        90: cv2.rotate(binary, cv2.ROTATE_90_COUNTERCLOCKWISE),
        -90: cv2.rotate(binary, cv2.ROTATE_90_CLOCKWISE),
        180: cv2.rotate(binary, cv2.ROTATE_180),
    }

    scores = {a: np.var(np.sum(r, axis=1)) for a, r in rotations.items()}
    return max(scores, key=scores.get)

def deskew_small_angle(binary_img):
    #  FIX: mở rộng range góc lên ±10° cho ảnh chụp tay bị nghiêng nhiều hơn
    # và dùng bước 0.5° để chính xác hơn
    angles = np.arange(-5, 5, 0.5)
    scores = [_find_score(binary_img, a) for a in angles]
    return angles[int(np.argmax(scores))]


# ═══════════════════════════════════════
# COLOR CLEAN
# ═══════════════════════════════════════

def remove_red_stamp(img):
    b, g, r = cv2.split(img)
    mask = ((r.astype(int) - g.astype(int) > 40) &
            (r.astype(int) - b.astype(int) > 40)).astype(np.uint8) * 255

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)

    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] > 500:
            img[labels == i] = [255, 255, 255]

    return img

def remove_blue_signature(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (90, 50, 50), (140, 255, 255))

    if np.sum(mask) == 0:
        return img

    return cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)


# ═══════════════════════════════════════
# CROP
# ═══════════════════════════════════════

def crop_whitespace(img, pad=20):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY_INV)

    coords = cv2.findNonZero(thresh)
    if coords is None:
        return img

    x, y, w, h = cv2.boundingRect(coords)

    return img[
        max(0, y - pad): y + h + pad,
        max(0, x - pad): x + w + pad
    ]


# ═══════════════════════════════════════
#  MỚI: UPSCALE cho ảnh chụp tay độ phân giải thấp
# ═══════════════════════════════════════

def upscale_if_needed(img, min_height=1800):
    """Upscale ảnh nếu chiều cao < min_height để OCR chính xác hơn."""
    h, w = img.shape[:2]
    if h < min_height:
        scale = min_height / h
        img = cv2.resize(img, (int(w * scale), int(h * scale)),
                         interpolation=cv2.INTER_CUBIC)
    return img


# ═══════════════════════════════════════
#  MỚI: DENOISE cho ảnh chụp tay có noise
# ═══════════════════════════════════════

def denoise(gray):
    """Khử noise nhẹ, giữ nét chữ."""
    return cv2.fastNlMeansDenoising(gray, h=15, templateWindowSize=7, searchWindowSize=21)


# ═══════════════════════════════════════
# MAIN PREPROCESS
# ═══════════════════════════════════════

def preprocess(image_input, is_photo=True):
    """
    Args:
        image_input: đường dẫn file (str) hoặc numpy array (BGR)
        is_photo: True nếu là ảnh chụp tay (thêm upscale + denoise)
                  False nếu là scan/PDF (giữ nguyên pipeline cũ)
    """
    img = cv2.imread(image_input) if isinstance(image_input, str) else image_input.copy()
    if img is None:
        return None

    #  Upscale trước khi xử lý nếu là ảnh chụp tay
    if is_photo:
        img = upscale_if_needed(img, min_height=2000)

    # rotate chính
    angle = detect_major_rotation(img)
    if angle == 90:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif angle == -90:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    elif angle == 180:
        img = cv2.rotate(img, cv2.ROTATE_180)

    # deskew nhỏ
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bin_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    small_angle = deskew_small_angle(bin_img)
    if abs(small_angle) > 0.3:   #  giảm ngưỡng từ 0.5 → 0.3 để deskew nhạy hơn
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), small_angle, 1)
        img = cv2.warpAffine(img, M, (w, h), borderValue=(255, 255, 255))

    # clean màu
    img = remove_red_stamp(img)
    img = remove_blue_signature(img)
    img = crop_whitespace(img)

    # grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    #  Denoise trước CLAHE nếu là ảnh chụp tay
    if is_photo:
        gray = denoise(gray)

    # CLAHE — tăng contrast cục bộ
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    #  Dùng medianBlur nhẹ hơn sau khi đã denoise
    if is_photo:
        gray = cv2.medianBlur(gray, 3)
    else:
        gray = cv2.medianBlur(gray, 3)

    #  Adaptive threshold thay vì Otsu global
    # — tốt hơn cho ảnh chụp tay có ánh sáng không đều
    if is_photo:
        thresh = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=31,   # kích thước vùng cục bộ
            C=10            # hằng số trừ đi
        )
    else:
        # giữ Otsu cho scan/PDF
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return thresh


# ═══════════════════════════════════════
# PDF → IMAGE
# ═══════════════════════════════════════

def pdf_to_image(pdf_path, page_num=0, dpi=300):
    doc = fitz.open(pdf_path)
    page = doc.load_page(page_num)

    pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72))

    n = pix.n
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, n)

    if n == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    return img
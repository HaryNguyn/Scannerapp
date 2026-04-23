import cv2
import numpy as np
import os
import threading
import subprocess
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from datetime import datetime
from untitled11 import scan_document, load_image

# Tạo thư mục lưu trữ cố định
SAVE_DIR = os.path.join(os.getcwd(), "data", "scanned", "saved_docs")
os.makedirs(SAVE_DIR, exist_ok=True)

THUMB_W = 160   # chiều rộng thumbnail trong gallery
THUMB_H = 120   # chiều cao thumbnail trong gallery
GALLERY_BG   = "#1e1e2e"
GALLERY_SEL  = "#4a90d9"   # màu viền khi chọn
GALLERY_NORM = "#2a2a3e"   # màu nền card bình thường
SIDEBAR_BG   = "#f5f5f5"

class DocumentScannerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Ứng dụng Quét Tài Liệu – Multi-Image")
        self.root.geometry("1380x750")
        self.root.minsize(1100, 600)

        # ── Trạng thái ảnh đang hiển thị ──
        self.original_image  = None
        self.processed_image = None
        self.display_image   = None
        self.last_saved_path = None
        self.current_filepath = None

        # ── Danh sách ảnh đã upload ──
        # Mỗi phần tử: dict {path, cv2_img, thumb_photo, selected, frame_widget, label_widget}
        self.image_list: list[dict] = []

        self.create_widgets()

    # ═══════════════════════════════════════════════
    #  LAYOUT
    # ═══════════════════════════════════════════════
    def create_widgets(self):
        # ─── Cột TRÁI: Sidebar điều khiển ───
        sidebar = tk.Frame(self.root, width=220, bg=SIDEBAR_BG)
        sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(8, 4), pady=8)
        sidebar.pack_propagate(False)
        self._build_sidebar(sidebar)

        # ─── Cột PHẢI: Gallery ảnh ───
        gallery_outer = tk.Frame(self.root, width=210, bg=GALLERY_BG)
        gallery_outer.pack(side=tk.RIGHT, fill=tk.Y, padx=(4, 8), pady=8)
        gallery_outer.pack_propagate(False)
        self._build_gallery_panel(gallery_outer)

        # ─── Cột GIỮA: Vùng hiển thị ảnh ───
        center = tk.Frame(self.root, bg="#2b2b2b")
        center.pack(side=tk.LEFT, expand=True, fill=tk.BOTH, padx=4, pady=8)
        self._build_center_panel(center)

    # ──────────────────────────────────────────────
    def _build_sidebar(self, parent):
        def section(text):
            tk.Label(parent, text=text, bg=SIDEBAR_BG, fg="#888",
                     font=("Arial", 8, "bold")).pack(pady=(12, 2), anchor=tk.W, padx=6)

        # Upload nhiều ảnh
        tk.Button(parent, text="📁  Tải nhiều ảnh lên",
                  command=self.upload_images,
                  bg="#4CAF50", fg="white", font=("Arial", 11, "bold"),
                  relief=tk.FLAT, padx=8, pady=6
                  ).pack(fill=tk.X, padx=6, pady=(8, 3))

        # Xử lý ảnh đang chọn
        tk.Button(parent, text="✂️  Quét & Cắt ảnh chọn",
                  command=self.scan_doc,
                  bg="#2196F3", fg="white", font=("Arial", 11),
                  relief=tk.FLAT, padx=8, pady=5
                  ).pack(fill=tk.X, padx=6, pady=3)

        tk.Button(parent, text="🔍  OCR ảnh chọn",
                  command=self.run_ocr,
                  bg="#9C27B0", fg="white", font=("Arial", 11),
                  relief=tk.FLAT, padx=8, pady=5
                  ).pack(fill=tk.X, padx=6, pady=3)

        tk.Button(parent, text="🗂️  OCR tất cả (batch)",
                  command=self.run_ocr_batch,
                  bg="#673AB7", fg="white", font=("Arial", 11),
                  relief=tk.FLAT, padx=8, pady=5
                  ).pack(fill=tk.X, padx=6, pady=3)

        # Chỉnh sửa hình ảnh
        section("── CHỈNH SỬA HÌNH ẢNH ──")

        tk.Label(parent, text="Độ sáng:", bg=SIDEBAR_BG, font=("Arial", 9)).pack(anchor=tk.W, padx=6)
        self.brightness_scale = tk.Scale(parent, from_=-100, to=100, orient=tk.HORIZONTAL,
                                          command=self.update_adjustments, bg=SIDEBAR_BG,
                                          highlightthickness=0)
        self.brightness_scale.set(0)
        self.brightness_scale.pack(fill=tk.X, padx=6)

        tk.Label(parent, text="Độ tương phản:", bg=SIDEBAR_BG, font=("Arial", 9)).pack(anchor=tk.W, padx=6, pady=(6, 0))
        self.contrast_scale = tk.Scale(parent, from_=0.5, to=3.0, resolution=0.1, orient=tk.HORIZONTAL,
                                        command=self.update_adjustments, bg=SIDEBAR_BG,
                                        highlightthickness=0)
        self.contrast_scale.set(1.0)
        self.contrast_scale.pack(fill=tk.X, padx=6)

        tk.Label(parent, text="Xoay ảnh (°):", bg=SIDEBAR_BG, font=("Arial", 9)).pack(anchor=tk.W, padx=6, pady=(6, 0))
        self.rotate_scale = tk.Scale(parent, from_=-180, to=180, orient=tk.HORIZONTAL,
                                      command=self.update_adjustments, bg=SIDEBAR_BG,
                                      highlightthickness=0)
        self.rotate_scale.set(0)
        self.rotate_scale.pack(fill=tk.X, padx=6, pady=(0, 6))
        # Lưu trữ
        section("── LƯU TRỮ ──")
        tk.Button(parent, text="💾  Lưu tài liệu",
                  command=self.save_image,
                  bg="#FF9800", fg="white", font=("Arial", 11, "bold"),
                  relief=tk.FLAT, padx=8, pady=5
                  ).pack(fill=tk.X, padx=6, pady=3)

        tk.Button(parent, text="📄  Xuất ảnh chọn → PDF",
                  command=self.export_selected_to_pdf,
                  bg="#E53935", fg="white", font=("Arial", 11, "bold"),
                  relief=tk.FLAT, padx=8, pady=5
                  ).pack(fill=tk.X, padx=6, pady=3)

        # Trạng thái file
        section("── ẢNH ĐANG XỬ LÝ ──")
        self.file_status_label = tk.Label(
            parent, text="(chưa có ảnh)",
            bg=SIDEBAR_BG, fg="#777", font=("Arial", 8),
            wraplength=200, justify=tk.LEFT
        )
        self.file_status_label.pack(fill=tk.X, padx=6, pady=(0, 8))

    # ──────────────────────────────────────────────
    def _build_gallery_panel(self, parent):
        # Header gallery
        hdr = tk.Frame(parent, bg=GALLERY_BG)
        hdr.pack(fill=tk.X, padx=6, pady=(8, 4))

        self.gallery_count_label = tk.Label(
            hdr, text="📷 Danh sách ảnh  (0)",
            bg=GALLERY_BG, fg="white", font=("Arial", 10, "bold")
        )
        self.gallery_count_label.pack(side=tk.LEFT)

        # Nút chọn tất cả / bỏ chọn
        btn_frame = tk.Frame(parent, bg=GALLERY_BG)
        btn_frame.pack(fill=tk.X, padx=6, pady=(0, 4))

        tk.Button(btn_frame, text="✔ Tất cả", command=self.select_all,
                  bg="#37474f", fg="white", font=("Arial", 8),
                  relief=tk.FLAT, padx=4
                  ).pack(side=tk.LEFT, padx=(0, 3))

        tk.Button(btn_frame, text="✘ Bỏ chọn", command=self.deselect_all,
                  bg="#37474f", fg="white", font=("Arial", 8),
                  relief=tk.FLAT, padx=4
                  ).pack(side=tk.LEFT, padx=(0, 3))

        tk.Button(btn_frame, text="🗑 Xóa chọn", command=self.remove_selected,
                  bg="#b71c1c", fg="white", font=("Arial", 8),
                  relief=tk.FLAT, padx=4
                  ).pack(side=tk.LEFT)

        # Caption hướng dẫn
        tk.Label(parent, text="Click = chọn · Ctrl+Click = đa chọn",
                 bg=GALLERY_BG, fg="#888", font=("Arial", 7)
                 ).pack(pady=(0, 4))

        # Canvas cuộn dọc
        canvas_frame = tk.Frame(parent, bg=GALLERY_BG)
        canvas_frame.pack(fill=tk.BOTH, expand=True)

        self.gallery_canvas = tk.Canvas(canvas_frame, bg=GALLERY_BG,
                                        highlightthickness=0)
        scrollbar = tk.Scrollbar(canvas_frame, orient=tk.VERTICAL,
                                  command=self.gallery_canvas.yview)
        self.gallery_canvas.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.gallery_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Frame bên trong canvas để chứa thumbnails
        self.gallery_inner = tk.Frame(self.gallery_canvas, bg=GALLERY_BG)
        self._gallery_window = self.gallery_canvas.create_window(
            (0, 0), window=self.gallery_inner, anchor=tk.NW
        )

        self.gallery_inner.bind("<Configure>", self._on_gallery_resize)
        self.gallery_canvas.bind("<Configure>", self._on_canvas_resize)

        # Cuộn chuột
        self.gallery_canvas.bind_all("<MouseWheel>", self._on_mousewheel)

    # ──────────────────────────────────────────────
    def _build_center_panel(self, parent):
        # Tiêu đề
        tk.Label(parent, text="Xem trước ảnh",
                 bg="#2b2b2b", fg="#cccccc", font=("Arial", 11, "bold")
                 ).pack(pady=(6, 0))

        self.image_label = tk.Label(
            parent,
            text="Chưa có ảnh.\nBấm 'Tải nhiều ảnh lên' rồi chọn ảnh trong gallery →",
            bg="#2b2b2b", fg="#666", font=("Arial", 12),
            justify=tk.CENTER
        )
        self.image_label.pack(expand=True, fill=tk.BOTH, padx=8, pady=8)

    # ═══════════════════════════════════════════════
    #  GALLERY – helpers
    # ═══════════════════════════════════════════════
    def _on_gallery_resize(self, event):
        self.gallery_canvas.configure(
            scrollregion=self.gallery_canvas.bbox("all")
        )

    def _on_canvas_resize(self, event):
        self.gallery_canvas.itemconfig(self._gallery_window, width=event.width)

    def _on_mousewheel(self, event):
        self.gallery_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _make_thumbnail(self, cv2_img) -> ImageTk.PhotoImage:
        """Tạo thumbnail PIL từ ảnh OpenCV."""
        rgb = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        pil.thumbnail((THUMB_W, THUMB_H), Image.LANCZOS)
        return ImageTk.PhotoImage(pil)

    def _add_to_gallery(self, entry: dict):
        """Tạo card thumbnail và gắn vào gallery_inner."""
        idx = len(self.image_list) - 1  # index trong image_list

        card = tk.Frame(self.gallery_inner, bg=GALLERY_NORM,
                        bd=2, relief=tk.FLAT, cursor="hand2")
        card.pack(fill=tk.X, padx=6, pady=4)

        img_lbl = tk.Label(card, image=entry["thumb_photo"],
                           bg=GALLERY_NORM, cursor="hand2")
        img_lbl.pack(pady=(6, 2))

        fname = os.path.basename(entry["path"])
        name_lbl = tk.Label(card, text=fname, bg=GALLERY_NORM, fg="#ccc",
                            font=("Arial", 7), wraplength=THUMB_W - 8)
        name_lbl.pack(pady=(0, 6))

        # Checkbox trạng thái
        check_var = tk.BooleanVar(value=False)
        chk = tk.Checkbutton(card, variable=check_var, bg=GALLERY_NORM,
                              activebackground=GALLERY_NORM,
                              command=lambda i=idx: self._toggle_check(i))
        chk.place(relx=1.0, rely=0.0, anchor=tk.NE, x=-2, y=2)

        entry["frame_widget"] = card
        entry["label_widget"] = img_lbl
        entry["check_var"]    = check_var
        entry["check_widget"] = chk

        # Bind click
        for widget in (card, img_lbl, name_lbl):
            widget.bind("<Button-1>",
                        lambda e, i=idx: self._on_card_click(e, i))
            widget.bind("<Double-Button-1>",
                        lambda e, i=idx: self._load_image_to_display(i))

        self._refresh_gallery_count()

    def _toggle_check(self, idx: int):
        entry = self.image_list[idx]
        entry["selected"] = entry["check_var"].get()
        self._update_card_style(idx)
        # Nếu chỉ chọn 1 ảnh, hiển thị luôn
        sel = self._selected_indices()
        if len(sel) == 1:
            self._load_image_to_display(sel[0])

    def _on_card_click(self, event, idx: int):
        ctrl = (event.state & 0x4) != 0  # Ctrl đang giữ?
        if not ctrl:
            # Bỏ chọn tất cả, chọn duy nhất idx
            for i, e in enumerate(self.image_list):
                e["selected"] = (i == idx)
                e["check_var"].set(i == idx)
                self._update_card_style(i)
            self._load_image_to_display(idx)
        else:
            # Ctrl+Click: toggle chọn
            self.image_list[idx]["selected"] = not self.image_list[idx]["selected"]
            self.image_list[idx]["check_var"].set(self.image_list[idx]["selected"])
            self._update_card_style(idx)
            sel = self._selected_indices()
            if len(sel) == 1:
                self._load_image_to_display(sel[0])

    def _update_card_style(self, idx: int):
        entry = self.image_list[idx]
        if entry["selected"]:
            entry["frame_widget"].config(bg=GALLERY_SEL, highlightbackground=GALLERY_SEL)
            entry["label_widget"].config(bg=GALLERY_SEL)
        else:
            entry["frame_widget"].config(bg=GALLERY_NORM)
            entry["label_widget"].config(bg=GALLERY_NORM)

    def _selected_indices(self) -> list[int]:
        return [i for i, e in enumerate(self.image_list) if e["selected"]]

    def _refresh_gallery_count(self):
        total = len(self.image_list)
        self.gallery_count_label.config(text=f"📷 Danh sách ảnh  ({total})")

    def select_all(self):
        for i, e in enumerate(self.image_list):
            e["selected"] = True
            e["check_var"].set(True)
            self._update_card_style(i)

    def deselect_all(self):
        for i, e in enumerate(self.image_list):
            e["selected"] = False
            e["check_var"].set(False)
            self._update_card_style(i)

    def remove_selected(self):
        indices = self._selected_indices()
        if not indices:
            messagebox.showwarning("Cảnh báo", "Chưa chọn ảnh nào để xóa!")
            return
        # Xóa widget rồi xóa khỏi list (duyệt ngược để giữ index)
        for i in reversed(indices):
            self.image_list[i]["frame_widget"].destroy()
            self.image_list.pop(i)
        # Nếu ảnh hiện tại bị xóa, reset display
        if self.current_filepath not in [e["path"] for e in self.image_list]:
            self.original_image  = None
            self.processed_image = None
            self.last_saved_path = None
            self.current_filepath = None
            self.image_label.config(image="", text="Ảnh đã bị xóa. Chọn ảnh khác từ gallery →")
            self.file_status_label.config(text="(chưa có ảnh)", fg="#777")
        self._refresh_gallery_count()

    # ═══════════════════════════════════════════════
    #  UPLOAD ảnh
    # ═══════════════════════════════════════════════
    def upload_images(self):
        """Mở dialog cho phép chọn NHIỀU ảnh cùng lúc."""
        filepaths = filedialog.askopenfilenames(
            title="Chọn ảnh (có thể chọn nhiều)",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp")]
        )
        if not filepaths:
            return

        added = 0
        errors = []
        existing_paths = {e["path"] for e in self.image_list}

        for fp in filepaths:
            if fp in existing_paths:
                continue  # Bỏ qua ảnh trùng
            try:
                cv2_img = load_image(fp)
                thumb   = self._make_thumbnail(cv2_img)
                entry   = {
                    "path":         fp,
                    "cv2_img":      cv2_img,
                    "thumb_photo":  thumb,
                    "selected":     False,
                    "frame_widget": None,
                    "label_widget": None,
                    "check_var":    None,
                    "check_widget": None,
                }
                self.image_list.append(entry)
                self._add_to_gallery(entry)
                added += 1
            except Exception as e:
                errors.append(f"{os.path.basename(fp)}: {e}")

        if errors:
            messagebox.showerror("Lỗi tải ảnh",
                                 f"Không thể tải {len(errors)} ảnh:\n" + "\n".join(errors))

        if added > 0:
            # Tự động chọn ảnh đầu tiên vừa thêm
            first_new_idx = len(self.image_list) - added
            self._on_card_click(type("E", (), {"state": 0})(), first_new_idx)

    # ─── Tải ảnh vào vùng xem trước ───
    def _load_image_to_display(self, idx: int):
        entry = self.image_list[idx]
        self.original_image   = entry["cv2_img"].copy()
        self.processed_image  = self.original_image.copy()
        self.current_filepath = entry["path"]
        self.last_saved_path  = None

        fname = os.path.basename(entry["path"])
        self.file_status_label.config(text=f"📂 {fname}", fg="#1a7acc")
        self.reset_sliders()
        self.show_image(self.processed_image)

    # ═══════════════════════════════════════════════
    #  XỬ LÝ ẢNH
    # ═══════════════════════════════════════════════
    def scan_doc(self):
        if self.original_image is None:
            messagebox.showwarning("Cảnh báo", "Chưa có ảnh nào đang hiển thị!")
            return
        try:
            result = scan_document(self.original_image)
            self.original_image  = result["cropped"]
            self.processed_image = self.original_image.copy()
            self.last_saved_path = None
            self.file_status_label.config(text="✂️ Đã cắt – chưa lưu", fg="#e67e00")
            self.reset_sliders()
            self.show_image(self.processed_image)

            # Cập nhật lại thumbnail trong gallery
            idx = self._active_gallery_index()
            if idx is not None:
                self.image_list[idx]["cv2_img"]     = self.original_image.copy()
                self.image_list[idx]["thumb_photo"]  = self._make_thumbnail(self.original_image)
                self.image_list[idx]["label_widget"].config(
                    image=self.image_list[idx]["thumb_photo"])

            messagebox.showinfo("Thành công", "Đã quét và cắt tài liệu tự động!")
        except Exception as e:
            messagebox.showerror("Lỗi", f"Có lỗi xảy ra khi quét: {str(e)}")

    def _active_gallery_index(self):
        for i, e in enumerate(self.image_list):
            if e["path"] == self.current_filepath:
                return i
        return None

    def update_adjustments(self, *args):
        if self.original_image is None:
            return
        brightness = self.brightness_scale.get()
        contrast   = self.contrast_scale.get()
        angle      = self.rotate_scale.get()

        self.processed_image = cv2.convertScaleAbs(
            self.original_image, alpha=contrast, beta=brightness)

        if angle != 0:
            (h, w) = self.processed_image.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, -angle, 1.0)
            cos   = np.abs(M[0, 0]); sin = np.abs(M[0, 1])
            new_w = int((h * sin) + (w * cos))
            new_h = int((h * cos) + (w * sin))
            M[0, 2] += (new_w / 2) - center[0]
            M[1, 2] += (new_h / 2) - center[1]
            self.processed_image = cv2.warpAffine(
                self.processed_image, M, (new_w, new_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(255, 255, 255))
        self.show_image(self.processed_image)

    def reset_sliders(self):
        self.brightness_scale.set(0)
        self.contrast_scale.set(1.0)
        self.rotate_scale.set(0)

    def save_image(self):
        if self.processed_image is None:
            messagebox.showwarning("Cảnh báo", "Không có ảnh nào để lưu!")
            return
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(SAVE_DIR, f"doc_{timestamp}.jpg")
        try:
            cv2.imwrite(save_path, self.processed_image)
            self.last_saved_path = save_path
            self.file_status_label.config(
                text=f"💾 {os.path.basename(save_path)}", fg="#2e7d32")
            messagebox.showinfo("Đã lưu",
                                f"Tài liệu đã được lưu tại:\n{save_path}")
        except Exception as e:
            messagebox.showerror("Lỗi", f"Lỗi khi lưu tệp: {str(e)}")

    # ═══════════════════════════════════════════════
    #  OCR – 1 ảnh
    # ═══════════════════════════════════════════════
    def run_ocr(self):
        # Đảm bảo có file để OCR
        if not self.last_saved_path or not os.path.exists(self.last_saved_path):
            if self.processed_image is None:
                messagebox.showwarning("Cảnh báo",
                                       "Hãy Tải lên ảnh và chọn ảnh trước khi chạy OCR!")
                return
            temp_path = os.path.join(SAVE_DIR, "temp_ocr.jpg")
            cv2.imwrite(temp_path, self.processed_image)
            self.last_saved_path = temp_path

        messagebox.showinfo("Thông báo OCR",
                            "Đang nạp mô hình AI (PaddleOCR + VietOCR).\n"
                            "Quá trình này có thể tốn một lúc, vui lòng đợi...")
        t = threading.Thread(
            target=self._ocr_worker,
            args=([self.last_saved_path], True),
            daemon=True)
        t.start()

    # ═══════════════════════════════════════════════
    #  OCR – batch nhiều ảnh được chọn
    # ═══════════════════════════════════════════════
    def run_ocr_batch(self):
        indices = self._selected_indices()
        if not indices:
            messagebox.showwarning("Cảnh báo",
                                   "Chưa chọn ảnh nào!\n"
                                   "Click vào ảnh trong gallery để chọn.")
            return

        paths = []
        for i in indices:
            e = self.image_list[i]
            # Lưu ảnh tạm
            tmp = os.path.join(SAVE_DIR, f"batch_ocr_{i}.jpg")
            cv2.imwrite(tmp, e["cv2_img"])
            paths.append(tmp)

        messagebox.showinfo("Thông báo OCR Batch",
                            f"Sẽ xử lý {len(paths)} ảnh đã chọn.\n"
                            "Đang nạp mô hình AI, vui lòng đợi...")
        t = threading.Thread(
            target=self._ocr_worker,
            args=(paths, False),
            daemon=True)
        t.start()

    def _ocr_worker(self, image_paths: list[str], single_mode: bool):
        """Worker thread chạy OCR cho 1 hoặc nhiều file."""
        python_exe  = os.path.join(os.getcwd(), "ocr_env_clean", "Scripts", "python.exe")
        script_path = os.path.join(os.getcwd(), "QA", "extract_text.py")
        if not os.path.exists(python_exe):
            python_exe = "python"

        my_env = os.environ.copy()
        my_env["PYTHONIOENCODING"] = "utf-8"
        my_env["PYTHONUTF8"] = "1"

        all_content = []

        for img_path in image_paths:
            try:
                cmd = f'"{python_exe}" "{script_path}" "{img_path}"'
                print(f"[OCR] Executing: {cmd}")
                result = subprocess.run(
                    cmd, shell=True, capture_output=True,
                    text=True, encoding="utf-8", errors="ignore", env=my_env)

                if result.returncode == 0:
                    out_file = os.path.join(os.getcwd(), "output.txt")
                    if os.path.exists(out_file):
                        with open(out_file, "r", encoding="utf-8") as f:
                            content = f.read()
                        header = f"{'='*40}\n📄 {os.path.basename(img_path)}\n{'='*40}\n"
                        all_content.append(header + content)
                    else:
                        all_content.append(f"[Không tìm thấy output.txt cho {img_path}]")
                else:
                    all_content.append(
                        f"[Lỗi OCR cho {os.path.basename(img_path)}]:\n{result.stderr}")
            except Exception as e:
                all_content.append(f"[Exception: {e}]")

        combined = "\n\n".join(all_content)
        self.root.after(0, self.show_ocr_result_window, combined)

    # ═══════════════════════════════════════════════
    #  CỬA SỔ KẾT QUẢ OCR
    # ═══════════════════════════════════════════════
    def show_ocr_result_window(self, text_content):
        top = tk.Toplevel(self.root)
        top.title("Kết quả Trích xuất Văn bản")
        top.geometry("750x560")

        text_area = tk.Text(top, wrap=tk.WORD, font=("Consolas", 11))
        text_area.pack(expand=True, fill=tk.BOTH, padx=10, pady=10)
        text_area.insert(tk.END, text_content)

        def copy_text():
            self.root.clipboard_clear()
            self.root.clipboard_append(text_area.get("1.0", tk.END))
            messagebox.showinfo("Thành công", "Đã sao chép vào Clipboard!")

        def download_text():
            fp = filedialog.asksaveasfilename(
                title="Lưu tệp Text", defaultextension=".txt",
                filetypes=[("Text files", "*.txt")])
            if fp:
                try:
                    with open(fp, "w", encoding="utf-8") as f:
                        f.write(text_area.get("1.0", tk.END))
                    messagebox.showinfo("Thành công", "Đã lưu tệp Text!")
                except Exception as e:
                    messagebox.showerror("Lỗi", str(e))

        def download_pdf():
            fp = filedialog.asksaveasfilename(
                title="Lưu tệp PDF", defaultextension=".pdf",
                filetypes=[("PDF files", "*.pdf")])
            if fp:
                
                try:
                    import fitz, textwrap
                    doc  = fitz.open()
                    font_path = "C:/Windows/Fonts/arial.ttf"
                    content   = text_area.get("1.0", tk.END)
                    lines = []
                    for line in content.split("\n"):
                        if line.strip() == "":
                            lines.append("")
                        else:
                            lines.extend(textwrap.wrap(line, width=100))

                    y_start = 50; x_start = 50; lh = 15; page_h = 792
                    page = doc.new_page()
                    fontname = "F0" if os.path.exists(font_path) else "helv"
                    if fontname == "F0":
                        page.insert_font(fontname="F0", fontfile=font_path)
                    y = y_start
                    for line in lines:
                        if y > page_h:
                            page = doc.new_page()
                            if fontname == "F0":
                                page.insert_font(fontname="F0", fontfile=font_path)
                            y = y_start
                        page.insert_text((x_start, y), line, fontname=fontname, fontsize=11)
                        y += lh
                    doc.save(fp)
                    messagebox.showinfo("Thành công", "Đã lưu PDF thành công!")
                except Exception as e:
                    messagebox.showerror("Lỗi PDF", str(e))

        btn_frame = tk.Frame(top)
        btn_frame.pack(pady=6)
        tk.Button(btn_frame, text="Sao chép toàn bộ", command=copy_text,
                  bg="#4CAF50", fg="white", font=("Arial", 11)
                  ).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Tải Text (.txt)", command=download_text,
                  bg="#2196F3", fg="white", font=("Arial", 11)
                  ).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Tải PDF (.pdf)", command=download_pdf,
                  bg="#F44336", fg="white", font=("Arial", 11)
                  ).pack(side=tk.LEFT, padx=5)

    # ═══════════════════════════════════════════════
    #  HIỂN THỊ ẢNH
    # ═══════════════════════════════════════════════
    def show_image(self, img):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]
        max_h, max_w = 640, 860
        scale = min(max_w / w, max_h / h)
        if scale < 1:
            img_rgb = cv2.resize(img_rgb,
                                 (int(w * scale), int(h * scale)),
                                 interpolation=cv2.INTER_AREA)
        pil = Image.fromarray(img_rgb)
        self.display_image = ImageTk.PhotoImage(pil)
        self.image_label.config(image=self.display_image, text="",
                                bg="#2b2b2b")

    # ─── Tương thích ngược: hàm upload_image cũ ───
    def upload_image(self):
        self.upload_images()

    # ═══════════════════════════════════════════════
    #  XUẤT ẢNH ĐÃ CHỌN → PDF
    # ═══════════════════════════════════════════════
    def export_selected_to_pdf(self):
        """Xuất các ảnh đang được chọn trong gallery thành 1 file PDF đa trang."""
        indices = self._selected_indices()
        if not indices:
            messagebox.showwarning(
                "Chưa chọn ảnh",
                "Vui lòng chọn ít nhất 1 ảnh trong gallery trước!\n"
                "(Click vào ảnh hoặc dùng nút ✔ Tất cả)"
            )
            return

        # Hỏi đường dẫn lưu PDF
        save_path = filedialog.asksaveasfilename(
            title="Lưu PDF",
            defaultextension=".pdf",
            filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")],
            initialfile=f"scan_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        )
        if not save_path:
            return

        # Cửa sổ tiến trình
        prog_win = tk.Toplevel(self.root)
        prog_win.title("Đang xuất PDF...")
        prog_win.geometry("420x140")
        prog_win.resizable(False, False)
        prog_win.grab_set()

        tk.Label(prog_win, text="Đang tạo file PDF, vui lòng đợi...",
                 font=("Arial", 11)).pack(pady=(18, 8))

        prog_bar_frame = tk.Frame(prog_win, bg="#e0e0e0", height=20)
        prog_bar_frame.pack(fill=tk.X, padx=20)
        prog_bar_fill = tk.Frame(prog_bar_frame, bg="#E53935", height=20, width=0)
        prog_bar_fill.place(x=0, y=0, relheight=1.0, width=0)

        self.prog_bar_fill  = prog_bar_fill
        self.prog_bar_frame = prog_bar_frame

        status_lbl = tk.Label(prog_win, text="", font=("Arial", 9), fg="#555")
        status_lbl.pack(pady=4)
        self._prog_status_lbl = status_lbl

        total = len(indices)

        def _export_worker():
            try:
                import fitz  # PyMuPDF

                doc = fitz.open()

                # Khổ A4 in pt (1pt = 1/72 inch)
                A4_W, A4_H = 595, 842
                MARGIN = 30  # pt

                for step, i in enumerate(indices, start=1):
                    entry   = self.image_list[i]
                    cv2_img = entry["cv2_img"]
                    fname   = os.path.basename(entry["path"])

                    # Cập nhật UI tiến trình (thread-safe qua after)
                    self.root.after(0, _update_progress, step, total, fname)

                    # Chuyển BGR → RGB PIL
                    rgb  = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
                    pil  = Image.fromarray(rgb)

                    # Tính kích thước vừa với A4 (giữ tỷ lệ)
                    max_w = A4_W - 2 * MARGIN
                    max_h = A4_H - 2 * MARGIN
                    img_w, img_h = pil.size
                    scale = min(max_w / img_w, max_h / img_h, 1.0)
                    new_w = int(img_w * scale)
                    new_h = int(img_h * scale)
                    pil   = pil.resize((new_w, new_h), Image.LANCZOS)

                    # Lưu PIL vào bytes PNG
                    import io
                    buf = io.BytesIO()
                    pil.save(buf, format="PNG")
                    buf.seek(0)
                    img_bytes = buf.read()

                    # Thêm trang A4 vào PDF
                    page = doc.new_page(width=A4_W, height=A4_H)

                    # Căn giữa ảnh trên trang
                    x0 = (A4_W - new_w) / 2
                    y0 = (A4_H - new_h) / 2
                    rect = fitz.Rect(x0, y0, x0 + new_w, y0 + new_h)
                    page.insert_image(rect, stream=img_bytes)

                    # In tên file nhỏ ở góc dưới
                    page.insert_text(
                        (MARGIN, A4_H - 14),
                        f"{step}/{total}  {fname}",
                        fontsize=8, color=(0.5, 0.5, 0.5)
                    )

                doc.save(save_path)
                doc.close()
                self.root.after(0, _done_success)

            except Exception as e:
                self.root.after(0, _done_error, str(e))

        def _update_progress(step, total, fname):
            try:
                bar_w = int(self.prog_bar_frame.winfo_width() * step / total)
                self.prog_bar_fill.place(width=bar_w)
                self._prog_status_lbl.config(
                    text=f"[{step}/{total}]  {fname}")
            except Exception:
                pass

        def _done_success():
            try:
                prog_win.destroy()
            except Exception:
                pass
            messagebox.showinfo(
                "Xuất PDF thành công!",
                f"Đã xuất {total} ảnh vào file PDF:\n{save_path}"
            )

        def _done_error(err):
            try:
                prog_win.destroy()
            except Exception:
                pass
            messagebox.showerror(
                "Lỗi xuất PDF",
                f"Có lỗi xảy ra:\n{err}\n\n"
                "(Đảm bảo thư viện PyMuPDF đã được cài.)"
            )

        # Chạy trong thread riêng để không đơ UI
        t = threading.Thread(target=_export_worker, daemon=True)
        t.start()


if __name__ == "__main__":
    root = tk.Tk()
    app = DocumentScannerApp(root)
    root.mainloop()

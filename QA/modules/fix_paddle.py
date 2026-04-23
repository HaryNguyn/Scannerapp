import site, os

for d in site.getsitepackages():
    path = os.path.join(d, "paddleocr", "paddleocr.py")
    if os.path.exists(path):
        print("🔧 Patching:", path)

        with open(path, "r", encoding="utf-8") as f:
            content = f.read()

        fixed = content.replace(
            "if not dt_boxes:",
            "if dt_boxes is None or (hasattr(dt_boxes, '__len__') and len(dt_boxes) == 0):"
        )

        with open(path, "w", encoding="utf-8") as f:
            f.write(fixed)

        print(" Done")
        
from pathlib import Path
from PIL import Image

bad = []
for p in Path("data").rglob("*"):
    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
        try:
            with Image.open(p) as img:
                img.verify()
        except Exception as e:
            bad.append((str(p), str(e)))

print(f"Checked. Bad files: {len(bad)}")
for path, err in bad:
    print(" -", path, ":", err)
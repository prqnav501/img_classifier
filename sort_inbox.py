from pathlib import Path
import shutil
import sys
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models
from train import get_device

THRESHOLD = 0.65  # below this probability -> uncertain


def main():
    inbox = Path("inbox")
    out_root = Path("sorted_out")
    device = get_device()
    ckpt = torch.load("model.pt", map_location=device)
    classes = ckpt["classes"]

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    preprocess = models.ResNet18_Weights.DEFAULT.transforms()
    exts = {".jpg", ".jpeg", ".png", ".webp"}

    files = [p for p in inbox.iterdir() if p.is_file() and p.suffix.lower() in exts]
    if not files:
        print("No images found in inbox\\")
        sys.exit(0)

    for p in files:
        with Image.open(p) as img:
            x = preprocess(img.convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0]
            conf, idx = probs.max(dim=0)

        conf_val = conf.item()
        dest_label = classes[idx.item()] if conf_val >= THRESHOLD else "uncertain"
        dest_dir = out_root / dest_label
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest_dir / p.name)

        top_str = ", ".join(f"{c}: {pr:.0%}" for c, pr in zip(classes, probs))
        print(f"{p.name} -> {dest_label} ({top_str})")


if __name__ == "__main__":
    main()
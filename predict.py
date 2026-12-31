import sys
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models
from train import get_device


def main():
    img_path = sys.argv[1]
    device = get_device()
    ckpt = torch.load("model.pt", map_location=device)

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(ckpt["classes"]))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    preprocess = models.ResNet18_Weights.DEFAULT.transforms()
    img = Image.open(img_path).convert("RGB")
    x = preprocess(img).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
        idx = probs.argmax().item()

    print(f"Predicted: {ckpt['classes'][idx]} ({probs[idx]:.0%})")


if __name__ == "__main__":
    main()
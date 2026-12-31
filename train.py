from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    device = get_device()
    print("Using device:", device)

    weights = models.ResNet18_Weights.DEFAULT
    eval_transform = weights.transforms()  # Exact resize/crop + ImageNet mean/std

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_data = datasets.ImageFolder("data/train", transform=train_transform)
    val_data = datasets.ImageFolder("data/val", transform=eval_transform)

    train_loader = DataLoader(train_data, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=16, shuffle=False, num_workers=0)

    model = models.resnet18(weights=weights)

    # Stage 1: freeze backbone, train only the new classifier head
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, len(train_data.classes))
    model = model.to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=1e-3, weight_decay=1e-4)

    best_acc = 0.0
    for epoch in range(1, 6):
        model.train()
        tr_correct = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()
            tr_correct += (outputs.argmax(1) == labels).sum().item()

        model.eval()
        va_correct = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                va_correct += (outputs.argmax(1) == labels).sum().item()

        va_acc = va_correct / len(val_data)
        print(
            f"[Head {epoch}] Train acc: {tr_correct / len(train_data):.0%} | "
            f"Val acc: {va_acc:.0%}"
        )
        if va_acc >= best_acc:
            best_acc = va_acc
            torch.save({"model_state": model.state_dict(), "classes": train_data.classes}, "model.pt")

    # Stage 2: unfreeze all layers with a smaller LR to adapt features gently
    for param in model.parameters():
        param.requires_grad = True
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    for epoch in range(1, 6):
        model.train()
        tr_correct = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()
            tr_correct += (outputs.argmax(1) == labels).sum().item()

        model.eval()
        va_correct = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                va_correct += (outputs.argmax(1) == labels).sum().item()

        va_acc = va_correct / len(val_data)
        print(
            f"[Fine-tune {epoch}] Train acc: {tr_correct / len(train_data):.0%} | "
            f"Val acc: {va_acc:.0%}"
        )
        if va_acc >= best_acc:
            best_acc = va_acc
            torch.save({"model_state": model.state_dict(), "classes": train_data.classes}, "model.pt")

    print(f"Done. Best val acc: {best_acc:.0%} (saved to model.pt)")


if __name__ == "__main__":
    main()
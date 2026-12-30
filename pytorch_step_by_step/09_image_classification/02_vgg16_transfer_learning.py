"""
09_image_classification / 02_vgg16_transfer_learning.py
원본 참고 / Original: 08_Image_classification/예제 8.05~8.06 데이터 시각화.ipynb,
                     예제 8.07~8.09 VGG-16 모델 실습.ipynb
병합 / Merged: ImageFolder 시각화 + VGG-16 미세조정 학습/평가/저장 통합.

필요 데이터 / Expected dataset structure:
  <data-root>/train/<class_name>/*.jpg
  <data-root>/test/<class_name>/*.jpg

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/09_image_classification/02_vgg16_transfer_learning.py --data-root path/to/pet --no-show
"""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torchvision.datasets import ImageFolder

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"

MEAN = [0.48235, 0.45882, 0.40784]
STD = [0.229, 0.224, 0.225]


def visualize_sample(loader: DataLoader, class_names: list[str], show: bool) -> None:
    images, labels = next(iter(loader))
    img = images[0].numpy().transpose((1, 2, 0))
    img = np.clip((np.array(STD) * img + np.array(MEAN)) * 255.0, 0, 255).astype(np.uint8)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(4.5, 4.5))
    plt.imshow(img)
    plt.title(f"Sample: {class_names[int(labels[0])]}")
    plt.axis("off")
    plt.tight_layout()
    out_path = OUTPUT_DIR / "09_pet_sample.png"
    plt.savefig(out_path, dpi=120)
    print(f"Saved sample preview to: {out_path}")
    if show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=BASE_DIR / "data" / "pet")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
        ]
    )

    train_ds = ImageFolder(args.data_root / "train", transform=transform)
    test_ds = ImageFolder(args.data_root / "test", transform=transform)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    visualize_sample(train_loader, train_ds.classes, show=not args.no_show)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    model.classifier[6] = nn.Linear(4096, len(train_ds.classes))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            loss = criterion(model(images), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch:2d}/{args.epochs} | Train Loss: {total_loss / len(train_loader):.4f}")

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    print(f"Test acc@1: {100.0 * correct / max(total, 1):.2f}%")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    save_path = MODEL_DIR / "VGG16_pet.pt"
    torch.save(model.state_dict(), save_path)
    print(f"Saved model weights -> {save_path}")


if __name__ == "__main__":
    main()

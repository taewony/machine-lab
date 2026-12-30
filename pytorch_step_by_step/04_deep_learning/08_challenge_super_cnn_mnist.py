"""
04_deep_learning / 08_challenge_super_cnn_mnist.py
원본 참고 / Original: 04_deep_learning/19_도전_03.py
수정 사항 / Fix:
- 누락된 import(`torch`, `nn`, `optim`, `transforms`, `datasets`, `plt`) 추가.
- 미설치된 scikit-learn confusion_matrix 대신 순수 PyTorch 구현 사용.
- 최고 성능 모델 가중치를 `outputs/models/best_cnn_model.pt`에 저장.
- --epochs 옵션 지원(기본 5 에폭: GPU에서 매우 빠르게 98%+ 달성!).

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/04_deep_learning/08_challenge_super_cnn_mnist.py --epochs 5 --no-show
"""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

BASE_DIR = Path(__file__).resolve().parent.parent
MNIST_DIR = BASE_DIR / "data" / "mnist"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"


class SuperCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2, 2), nn.Dropout2d(0.25),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2, 2), nn.Dropout2d(0.25),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Dropout2d(0.25),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        return self.fc(x)


def compute_confusion_matrix(y_true: torch.Tensor, y_pred: torch.Tensor, num_classes: int = 10) -> torch.Tensor:
    cm = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    idx = y_true * num_classes + y_pred
    cm.view(-1).index_add_(0, idx, torch.ones_like(idx, dtype=torch.int64))
    return cm


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_tf = transforms.Compose(
        [
            transforms.RandomRotation(10),
            transforms.RandomAffine(0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])

    train_ds = datasets.MNIST(MNIST_DIR, train=True, download=True, transform=train_tf)
    test_ds = datasets.MNIST(MNIST_DIR, train=False, download=True, transform=test_tf)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=1000, shuffle=False)

    model = SuperCNN().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"SuperCNN | params={n_params:,} | device={device} | epochs={args.epochs}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.7)

    best_acc = 0.0
    train_losses, test_accs = [], []
    best_path = MODEL_DIR / "best_cnn_model.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        train_losses.append(avg_loss)

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                correct += (model(x).argmax(dim=1) == y).sum().item()
                total += y.size(0)
        acc = 100.0 * correct / total
        test_accs.append(acc)
        scheduler.step()

        marker = ""
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), best_path)
            marker = "  [BEST saved]"
        print(f"Epoch {epoch:2d}/{args.epochs} | Loss: {avg_loss:.4f} | Test Acc: {acc:.2f}%{marker}")

    # 최고 모델로 혼동 행렬 계산
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    model.eval()
    all_t, all_p = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            all_p.append(model(x).argmax(dim=1).cpu())
            all_t.append(y)
    cm = compute_confusion_matrix(torch.cat(all_t), torch.cat(all_p)).numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    axes[0].plot(range(1, args.epochs + 1), train_losses, "b-o", label="Train Loss")
    axes[0].set_title("SuperCNN Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(range(1, args.epochs + 1), test_accs, "g-o", label="Test Accuracy")
    axes[1].axhline(98.0, color="r", linestyle="--", label="Target (98%)")
    axes[1].set_title("SuperCNN Test Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[2])
    axes[2].set_title(f"Confusion Matrix (Best={best_acc:.2f}%)")
    axes[2].set_xlabel("Predicted")
    axes[2].set_ylabel("Actual")

    plt.tight_layout()
    out_path = OUTPUT_DIR / "04_super_cnn_mnist.png"
    plt.savefig(out_path, dpi=120)
    print(f"\nBest Accuracy: {best_acc:.2f}% | Goal (98%): {'ACHIEVED!' if best_acc >= 98 else 'Not yet'}")
    print(f"Saved model: {best_path}")
    print(f"Saved plot : {out_path}")

    if not args.no_show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()

"""
04_deep_learning / 06_mnist_mlp_train_eval_analysis.py
원본 참고 / Original: 04_deep_learning/12_분류_모델_평가.py, 14_모델_정의.py, 15_1_손실_곡선.py
수정 사항 / Fix:
- 14 -> 15 파일 간 전역 변수 의존성 제거(단일 독립 실행).
- 미설치된 scikit-learn confusion_matrix 대신 순수 PyTorch 구현 사용.
- 원본 14번의 `mask.nonzero().squeeze()` 0-d 텐서 순회 버그 수정(`flatten()` 사용).
- GPU 자동 활용 + 결과 그래프(손실 곡선, 오답 사례, 혼동 행렬) 저장.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/04_deep_learning/06_mnist_mlp_train_eval_analysis.py --no-show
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


class MNISTNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.network = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(self.flatten(x))


def compute_confusion_matrix(y_true: torch.Tensor, y_pred: torch.Tensor, num_classes: int = 10) -> torch.Tensor:
    cm = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    idx = y_true * num_classes + y_pred
    cm.view(-1).index_add_(0, idx, torch.ones_like(idx, dtype=torch.int64))
    return cm


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | epochs={args.epochs}")

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    train_ds = datasets.MNIST(root=MNIST_DIR, train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root=MNIST_DIR, train=False, download=True, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=1000, shuffle=False)

    model = MNISTNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    train_losses: list[float] = []
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        avg_loss = running_loss / len(train_loader)
        train_losses.append(avg_loss)
        print(f"Epoch {epoch+1}/{args.epochs} | Train Loss: {avg_loss:.4f}")

    # 평가 + 오답 수집 + 전체 예측 수집
    model.eval()
    all_preds, all_labels = [], []
    wrong_images, wrong_preds, wrong_targets = [], [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())

            if len(wrong_images) < 6:
                wrong_idxs = (preds != labels).nonzero(as_tuple=False).flatten()
                for idx in wrong_idxs:
                    if len(wrong_images) >= 6:
                        break
                    i = int(idx.item())
                    wrong_images.append(images[i].cpu().squeeze())
                    wrong_preds.append(int(preds[i].item()))
                    wrong_targets.append(int(labels[i].item()))

    all_preds_t = torch.cat(all_preds)
    all_labels_t = torch.cat(all_labels)
    accuracy = (all_preds_t == all_labels_t).float().mean().item() * 100
    print(f"\nTest Accuracy: {accuracy:.2f}%")

    cm = compute_confusion_matrix(all_labels_t, all_preds_t, num_classes=10).numpy()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(14, 4.8))

    ax1 = fig.add_subplot(1, 3, 1)
    ax1.plot(range(1, len(train_losses) + 1), train_losses, "o-", label="Train Loss")
    ax1.set_title("Training Loss Curve")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2 = fig.add_subplot(1, 3, 2)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax2)
    ax2.set_title(f"Confusion Matrix (Acc={accuracy:.2f}%)")
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("Actual")

    # 오답 6개 2x3 미니 그리드
    gs = fig.add_gridspec(2, 3, left=0.71, right=0.98, top=0.84, bottom=0.14, hspace=0.45, wspace=0.2)
    fig.text(0.845, 0.93, "Sample Misclassifications", ha="center", fontsize=11, weight="bold")
    for k in range(len(wrong_images)):
        axw = fig.add_subplot(gs[k // 3, k % 3])
        axw.imshow(wrong_images[k], cmap="gray")
        axw.set_title(f"T:{wrong_targets[k]} P:{wrong_preds[k]}", fontsize=8)
        axw.axis("off")

    fig.subplots_adjust(left=0.05, right=0.66, wspace=0.32, bottom=0.14, top=0.86)
    out_path = OUTPUT_DIR / "04_mnist_mlp_analysis.png"
    fig.savefig(out_path, dpi=120)
    print(f"Saved analysis plot to: {out_path}")

    if not args.no_show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()

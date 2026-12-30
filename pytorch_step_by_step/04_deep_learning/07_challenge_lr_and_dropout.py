"""
04_deep_learning / 07_challenge_lr_and_dropout.py
원본 참고 / Original: 04_deep_learning/13_하이퍼파라미터_튜닝*.py, 17_도전_01.py, 18_도전_02.py
수정 사항 / Fix:
- 원본 13번 버그 수정: evaluate()의 정확도(%)를 `final_losses`에 넣고 "Final Loss"로 그리던 오류 수정.
- 원본 18번 버그 수정: `import` 누락 수정 및 하드코딩된 예시 막대 값([15, 8, 3, 12])을 실제 측정한 과적합 점수로 교체.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/04_deep_learning/07_challenge_lr_and_dropout.py --no-show
  uv run --no-sync python torch_lab/pytorch_step_by_step/04_deep_learning/07_challenge_lr_and_dropout.py --mode lr --no-show
  uv run --no-sync python torch_lab/pytorch_step_by_step/04_deep_learning/07_challenge_lr_and_dropout.py --mode dropout --no-show
"""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

BASE_DIR = Path(__file__).resolve().parent.parent
MNIST_DIR = BASE_DIR / "data" / "mnist"
OUTPUT_DIR = BASE_DIR / "outputs"


def load_mnist() -> tuple[datasets.MNIST, datasets.MNIST]:
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    train_ds = datasets.MNIST(MNIST_DIR, train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(MNIST_DIR, train=False, download=True, transform=transform)
    return train_ds, test_ds


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += criterion(out, y).item()
            correct += (out.argmax(dim=1) == y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total, total_loss / len(loader)


def run_lr_experiment(device: torch.device, show: bool) -> None:
    print("=== Experiment 1: Learning Rate Comparison (SGD) ===")
    train_ds, test_ds = load_mnist()
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=1000, shuffle=False)

    learning_rates = [0.001, 0.01, 0.1, 1.0]
    colors = ["tab:blue", "tab:green", "tab:red", "tab:orange"]
    all_losses: dict[float, list[float]] = {}
    final_accs: list[float] = []

    for lr in learning_rates:
        torch.manual_seed(42)
        model = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10)).to(device)
        opt = optim.SGD(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        losses = []
        for epoch in range(8):
            model.train()
            ep_loss, batches = 0.0, 0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                opt.step()
                ep_loss += loss.item()
                batches += 1
                if batches >= 100:
                    break
            losses.append(ep_loss / batches)

        acc, test_loss = evaluate(model, test_loader, criterion, device)
        all_losses[lr] = losses
        final_accs.append(acc)
        print(f"  LR={lr:<5} | Final Train Loss={losses[-1]:.4f} | Test Loss={test_loss:.4f} | Test Acc={acc:.2f}%")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for lr, c in zip(learning_rates, colors):
        axes[0].plot(all_losses[lr], color=c, marker="o", label=f"LR={lr}")
    axes[0].set_title("Training Loss Curves by Learning Rate")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    bars = axes[1].bar([str(lr) for lr in learning_rates], final_accs, color=colors)
    axes[1].set_title("Test Accuracy by Learning Rate")
    axes[1].set_xlabel("Learning Rate")
    axes[1].set_ylabel("Test Accuracy (%)")
    for b, a in zip(bars, final_accs):
        axes[1].text(b.get_x() + b.get_width() / 2, a + 1.0, f"{a:.1f}%", ha="center", fontsize=9)
    axes[1].set_ylim(0, 105)
    axes[1].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out_path = OUTPUT_DIR / "04_lr_experiment.png"
    plt.savefig(out_path, dpi=120)
    print(f"Saved plot to: {out_path}")
    if show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def run_dropout_experiment(device: torch.device, show: bool) -> None:
    print("\n=== Experiment 2: Overfitting Detective (Dropout Rate) ===")
    train_ds, test_ds = load_mnist()
    # 과적합 유도를 위해 훈련 데이터 1000개만 사용, 빠른 평가를 위해 테스트도 고정 2000개 샘플 사용
    # 전체 텐서를 한 번에 device에 올려 DataLoader CPU 병목을 제거
    x_tr_all = torch.stack([train_ds[i][0] for i in range(1000)]).to(device)
    y_tr_all = torch.tensor([train_ds[i][1] for i in range(1000)], device=device)
    x_te_all = torch.stack([test_ds[i][0] for i in range(2000)]).to(device)
    y_te_all = torch.tensor([test_ds[i][1] for i in range(2000)], device=device)

    dropout_rates = [0.0, 0.2, 0.5, 0.8]
    colors = ["tab:red", "tab:orange", "tab:green", "tab:blue"]
    overfit_gaps: list[float] = []

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    for dr, c in zip(dropout_rates, colors):
        torch.manual_seed(42)
        model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 512), nn.ReLU(), nn.Dropout(dr),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(dr),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dr),
            nn.Linear(128, 10),
        ).to(device)
        opt = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        train_accs, test_accs = [], []
        n_train = x_tr_all.size(0)
        batch_size = 64
        for epoch in range(25):
            model.train()
            perm = torch.randperm(n_train, device=device)
            for start in range(0, n_train, batch_size):
                idx = perm[start : start + batch_size]
                opt.zero_grad()
                loss = criterion(model(x_tr_all[idx]), y_tr_all[idx])
                loss.backward()
                opt.step()

            model.eval()
            with torch.no_grad():
                tr_acc = (model(x_tr_all).argmax(dim=1) == y_tr_all).float().mean().item() * 100.0
                te_acc = (model(x_te_all).argmax(dim=1) == y_te_all).float().mean().item() * 100.0
            train_accs.append(tr_acc)
            test_accs.append(te_acc)

        gap = train_accs[-1] - test_accs[-1]
        overfit_gaps.append(gap)
        print(f"  Dropout={dr} | Train Acc={train_accs[-1]:.1f}% | Test Acc={test_accs[-1]:.1f}% | Gap={gap:.1f}%")

        axes[0].plot(train_accs, color=c, linestyle="-", label=f"Train ({dr})")
        axes[1].plot(test_accs, color=c, linestyle="-", label=f"Test ({dr})")

    axes[0].set_title("Train Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Test Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    bars = axes[2].bar([str(d) for d in dropout_rates], overfit_gaps, color=colors)
    axes[2].set_title("Measured Overfitting Gap (Train - Test)")
    axes[2].set_xlabel("Dropout Rate")
    axes[2].set_ylabel("Gap (% pts)")
    for b, g in zip(bars, overfit_gaps):
        axes[2].text(b.get_x() + b.get_width() / 2, g + 0.4, f"{g:.1f}%", ha="center", fontsize=9)
    axes[2].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out_path = OUTPUT_DIR / "04_dropout_experiment.png"
    plt.savefig(out_path, dpi=120)
    print(f"Saved plot to: {out_path}")
    if show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["lr", "dropout", "both"], default="both")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    show = not args.no_show

    if args.mode in ("lr", "both"):
        run_lr_experiment(device, show)
    if args.mode in ("dropout", "both"):
        run_dropout_experiment(device, show)


if __name__ == "__main__":
    main()

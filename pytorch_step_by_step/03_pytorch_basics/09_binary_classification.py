"""
03_pytorch_basics / 09_binary_classification.py
원본 참고 / Original: 03_pytorch_basics/ex_3.53~3.56 이진 분류.py
수정 사항 / Fix:
- 없는 `../datasets/binary.csv` 대신 data/binary.csv를 자동 생성.
- 검증 정확도(Accuracy) 계산을 추가하여 학습 결과를 직관적으로 확인.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/03_pytorch_basics/09_binary_classification.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset, random_split

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "binary.csv"


def ensure_binary_csv(path: Path, n_samples: int = 400) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(42)
        x = rng.normal(0.0, 1.0, size=(n_samples, 3))
        logits = 1.5 * x[:, 0] - 2.0 * x[:, 1] + 0.8 * x[:, 2] + 0.2
        y = (logits > 0).astype(int)
        df = pd.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "x3": x[:, 2], "y": y})
        df.to_csv(path, index=False)
        print(f"Generated synthetic binary dataset: {path} ({n_samples} rows)")
    return path


class BinaryDataset(Dataset):
    def __init__(self, path: Path):
        df = pd.read_csv(path)
        self.x = torch.tensor(df[["x1", "x2", "x3"]].values, dtype=torch.float32)
        self.y = torch.tensor(df["y"].values, dtype=torch.float32).unsqueeze(1)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]

    def __len__(self) -> int:
        return len(self.x)


class BinaryClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Sequential(nn.Linear(3, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


def main() -> None:
    torch.manual_seed(42)
    ensure_binary_csv(DATA_PATH)

    dataset = BinaryDataset(DATA_PATH)
    n_train = int(len(dataset) * 0.8)
    n_val = int(len(dataset) * 0.1)
    n_test = len(dataset) - n_train - n_val
    train_ds, val_ds, test_ds = random_split(
        dataset, [n_train, n_val, n_test], generator=torch.Generator().manual_seed(4)
    )

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BinaryClassifier().to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.05)

    for epoch in range(200):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = criterion(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch+1:3d} | Train BCE Loss: {total_loss/len(train_loader):.4f}")

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            probs = model(x)
            preds = (probs >= 0.5).float()
            correct += (preds == y).sum().item()
            total += y.size(0)
    print(f"\nValidation Accuracy: {100 * correct / total:.2f}% ({correct}/{total})")
    print(f"Learned weight: {model.layer[0].weight.detach().cpu().numpy().ravel().round(2)}")
    print(f"Learned bias  : {model.layer[0].bias.detach().cpu().item():.2f}")


if __name__ == "__main__":
    main()

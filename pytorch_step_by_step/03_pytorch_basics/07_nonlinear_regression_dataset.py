"""
03_pytorch_basics / 07_nonlinear_regression_dataset.py
원본 참고 / Original: 03_pytorch_basics/ex_3.35~3.43 비선형 회귀.py,
                     ex_3.44~3.46 검증용 데이터세트를 통한 평가.py
수정 사항 / Fix:
- 원본의 존재하지 않는 `../datasets/non_linear.csv` 대신 data/non_linear.csv를 자동 생성합니다.
  (실제 데이터 관계: y = 3.1 * x^2 + 1.5 * x + 2.0 + noise)
- random_split으로 train/val/test 분리 및 평가 코드를 포함합니다.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/03_pytorch_basics/07_nonlinear_regression_dataset.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset, random_split

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "non_linear.csv"


def ensure_nonlinear_csv(path: Path, n_samples: int = 200) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(42)
        x = rng.uniform(-10.0, 10.0, size=n_samples)
        y = 3.1 * x**2 + 1.5 * x + 2.0 + rng.normal(0.0, 5.0, size=n_samples)
        pd.DataFrame({"x": x, "y": y}).to_csv(path, index=False)
        print(f"Generated synthetic dataset: {path} ({n_samples} rows)")
    return path


class CustomDataset(Dataset):
    def __init__(self, file_path: Path):
        df = pd.read_csv(file_path)
        self.x = df.iloc[:, 0].values
        self.y = df.iloc[:, 1].values

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        # 다항 특성(polynomial feature): [x^2, x]
        x = torch.tensor([self.x[index] ** 2, self.x[index]], dtype=torch.float32)
        y = torch.tensor([self.y[index]], dtype=torch.float32)
        return x, y

    def __len__(self) -> int:
        return len(self.x)


class CustomModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


def main() -> None:
    torch.manual_seed(42)
    ensure_nonlinear_csv(DATA_PATH)

    dataset = CustomDataset(DATA_PATH)
    n_total = len(dataset)
    n_train = int(n_total * 0.8)
    n_val = int(n_total * 0.1)
    n_test = n_total - n_train - n_val

    train_ds, val_ds, test_ds = random_split(
        dataset, [n_train, n_val, n_test], generator=torch.Generator().manual_seed(42)
    )
    print(f"Split sizes -> train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CustomModel().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.05)

    for epoch in range(600):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = criterion(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 150 == 0:
            w = model.layer.weight.detach().cpu().numpy().ravel()
            b = model.layer.bias.detach().cpu().item()
            print(
                f"Epoch {epoch+1:4d} | Train MSE: {total_loss/len(train_loader):7.2f} "
                f"| y ≈ {w[0]:.2f}*x² + {w[1]:.2f}*x + {b:.2f}"
            )

    def eval_mse(loader: DataLoader) -> float:
        model.eval()
        losses = []
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                losses.append(criterion(model(x), y).item())
        return float(np.mean(losses))

    print(f"\nValidation MSE : {eval_mse(val_loader):.2f}")
    print(f"Test MSE       : {eval_mse(test_loader):.2f}")
    print("True formula   : y = 3.10*x² + 1.50*x + 2.00 (+ noise)")


if __name__ == "__main__":
    main()

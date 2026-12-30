"""
05_pytorch_advanced / 03_regularization_l1_l2_wd.py
원본 참고 / Original: 04_pytorch_advanced/예제 4.05 L1 정칙화, 4.06 L2 정칙화, 4.07 가중치 감쇠
수정 사항 / Improvement: 원본의 불완전한 루프 스니펫을 완전히 실행 가능한 비교 실험으로 재작성.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/05_pytorch_advanced/03_regularization_l1_l2_wd.py
"""

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset


def make_loader() -> DataLoader:
    torch.manual_seed(0)
    x = torch.randn(128, 20)
    true_w = torch.zeros(20, 1)
    true_w[:4] = torch.tensor([[3.0], [-2.5], [1.8], [-1.2]])
    y = x @ true_w + 0.5 * torch.randn(128, 1)
    return DataLoader(TensorDataset(x, y), batch_size=32, shuffle=True)


def train_variant(mode: str, loader: DataLoader, epochs: int = 80) -> dict[str, float]:
    torch.manual_seed(42)
    model = nn.Linear(20, 1)
    criterion = nn.MSELoss()

    if mode == "weight_decay":
        optimizer = optim.SGD(model.parameters(), lr=0.05, weight_decay=0.1)
    else:
        optimizer = optim.SGD(model.parameters(), lr=0.05)

    last_data_loss = 0.0
    for _ in range(epochs):
        for x, y in loader:
            pred = model(x)
            data_loss = criterion(pred, y)

            if mode == "l1":
                penalty = 0.1 * sum(p.abs().sum() for p in model.parameters())
                loss = data_loss + penalty
            elif mode == "l2":
                penalty = 0.05 * sum(p.pow(2.0).sum() for p in model.parameters())
                loss = data_loss + penalty
            else:
                loss = data_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            last_data_loss = data_loss.item()

    w = model.weight.detach().squeeze()
    l1_norm = w.abs().sum().item()
    l2_norm = w.norm().item()
    near_zero = int((w.abs() < 0.05).sum().item())
    return {
        "data_loss": last_data_loss,
        "l1_norm": l1_norm,
        "l2_norm": l2_norm,
        "near_zero": near_zero,
    }


def main() -> None:
    loader = make_loader()
    print("=== Comparing Regularization Methods (20 features, only 4 informative) ===")
    print(f"{'Mode':14s} | {'MSE Loss':>9s} | {'L1 Norm':>8s} | {'L2 Norm':>8s} | {'|w|<0.05':>8s}")
    print("-" * 60)
    for mode in ["none", "l1", "l2", "weight_decay"]:
        stats = train_variant(mode, loader)
        print(
            f"{mode:14s} | {stats['data_loss']:9.4f} | {stats['l1_norm']:8.3f} | "
            f"{stats['l2_norm']:8.3f} | {stats['near_zero']:6d}/20"
        )
    print("\nNote: L1 encourages sparsity (more weights near zero); L2/weight_decay shrink norms smoothly.")


if __name__ == "__main__":
    main()

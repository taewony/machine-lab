"""
03_pytorch_basics / 06_multiple_linear_regression.py
원본 참고 / Original: 03_pytorch_basics/ex_3.29~3.33 다중 선형 회귀.py,
                     ex_3.34 편향 제거.py

학습 목표 / Learning Objectives:
- TensorDataset과 DataLoader로 미니배치 학습을 수행한다.
- bias=True vs bias=False의 차이를 실제 손실값으로 비교한다.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/03_pytorch_basics/06_multiple_linear_regression.py
"""

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset


def train_multiple_regression(use_bias: bool, epochs: int = 3000) -> float:
    torch.manual_seed(42)
    train_x = torch.FloatTensor([[1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7]])
    train_y = torch.FloatTensor(
        [[0.1, 1.5], [1.0, 2.8], [1.9, 4.1], [2.8, 5.4], [3.7, 6.7], [4.6, 8.0]]
    )

    dataset = TensorDataset(train_x, train_y)
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True, drop_last=True)

    model = nn.Linear(2, 2, bias=use_bias)
    criterion = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=0.005)

    final_cost = 0.0
    for epoch in range(epochs):
        total = 0.0
        for x, y in dataloader:
            loss = criterion(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        final_cost = total / len(dataloader)
        if (epoch + 1) % 1000 == 0:
            print(f"  [bias={str(use_bias):5s}] Epoch {epoch+1:4d} | Cost: {final_cost:.6f}")

    print(f"  Learned weight:\n{model.weight.detach()}")
    if use_bias:
        print(f"  Learned bias  : {model.bias.detach()}")
    return final_cost


def main() -> None:
    print("=== Comparing bias=True vs bias=False ===")
    cost_with_bias = train_multiple_regression(use_bias=True)
    print()
    cost_no_bias = train_multiple_regression(use_bias=False)

    print("\nSummary:")
    print(f"  Final MSE (bias=True)  : {cost_with_bias:.6f}")
    print(f"  Final MSE (bias=False) : {cost_no_bias:.6f}")


if __name__ == "__main__":
    main()

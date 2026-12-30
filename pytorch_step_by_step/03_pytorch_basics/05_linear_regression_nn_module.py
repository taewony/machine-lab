"""
03_pytorch_basics / 05_linear_regression_nn_module.py
원본 참고 / Original: 03_pytorch_basics/ex_3.26~3.28 신경망 패키지 적용.py

학습 목표 / Learning Objectives:
- 수동 weight/bias 텐서 대신 nn.Linear(1, 1)과 nn.MSELoss()를 사용한다.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/03_pytorch_basics/05_linear_regression_nn_module.py
"""

import torch
from torch import nn, optim


def main() -> None:
    torch.manual_seed(42)

    x = torch.arange(1, 31, dtype=torch.float32).reshape(-1, 1)
    y = torch.tensor(
        [
            [0.94], [1.98], [2.88], [3.92], [3.96], [4.55], [5.64], [6.3], [7.44], [9.1],
            [8.46], [9.5], [10.67], [11.16], [14.0], [11.83], [14.4], [14.25], [16.2], [16.32],
            [17.46], [19.8], [18.0], [21.34], [22.0], [22.5], [24.57], [26.04], [21.6], [28.8],
        ]
    )

    model = nn.Linear(1, 1)
    criterion = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001)

    print("=== Linear Regression with torch.nn.Linear & MSELoss ===")
    for epoch in range(10000):
        output = model(x)
        loss = criterion(output, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 2000 == 0:
            w = model.weight.item()
            b = model.bias.item()
            print(f"Epoch {epoch+1:5d} | w={w:.4f}, b={b:.4f} | Loss={loss.item():.4f}")


if __name__ == "__main__":
    main()

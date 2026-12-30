"""
03_pytorch_basics / 04_linear_regression_pytorch.py
원본 참고 / Original: 03_pytorch_basics/ex_3.18~3.24, ex_3.25

학습 목표 / Learning Objectives:
- Autograd와 optim.SGD로 단순 선형 회귀를 구현한다.
- zero_grad() -> cost.backward() -> optimizer.step() 각 단계에서 gradient와 weight가 어떻게 바뀌는지 확인한다.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/03_pytorch_basics/04_linear_regression_pytorch.py
"""

import torch
from torch import optim


def main() -> None:
    x = torch.arange(1, 31, dtype=torch.float32).reshape(-1, 1)
    y = torch.tensor(
        [
            [0.94], [1.98], [2.88], [3.92], [3.96], [4.55], [5.64], [6.3], [7.44], [9.1],
            [8.46], [9.5], [10.67], [11.16], [14.0], [11.83], [14.4], [14.25], [16.2], [16.32],
            [17.46], [19.8], [18.0], [21.34], [22.0], [22.5], [24.57], [26.04], [21.6], [28.8],
        ]
    )

    # Part 1: Step-by-step trace of zero_grad / backward / step (ex_3.25)
    print("=== Part 1: Tracing zero_grad(), backward(), step() ===")
    w = torch.zeros(1, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = optim.SGD([w, b], lr=0.001)

    for epoch in range(3):
        hypothesis = w * x + b
        cost = torch.mean((hypothesis - y) ** 2)

        print(f"\nEpoch {epoch+1}")
        print(f"  [1] before zero_grad : grad={w.grad}, w={w.item():.5f}")
        opt.zero_grad()
        print(f"  [2] after  zero_grad : grad={w.grad}, w={w.item():.5f}")
        cost.backward()
        print(f"  [3] after  backward  : grad={w.grad.item():.5f}, w={w.item():.5f}")
        opt.step()
        print(f"  [4] after  step      : grad={w.grad.item():.5f}, w={w.item():.5f}")

    # Part 2: Full training (ex_3.18~3.24)
    print("\n=== Part 2: Full PyTorch Linear Regression (10,000 epochs) ===")
    weight = torch.zeros(1, requires_grad=True)
    bias = torch.zeros(1, requires_grad=True)
    optimizer = optim.SGD([weight, bias], lr=0.001)

    for epoch in range(10000):
        hypothesis = weight * x + bias
        cost = torch.mean((hypothesis - y) ** 2)

        optimizer.zero_grad()
        cost.backward()
        optimizer.step()

        if (epoch + 1) % 2000 == 0:
            print(
                f"Epoch {epoch+1:5d} | Weight: {weight.item():.4f} | "
                f"Bias: {bias.item():.4f} | Cost: {cost.item():.4f}"
            )


if __name__ == "__main__":
    main()

"""
04_deep_learning / 02_forward_loss_and_backprop.py
원본 참고 / Original: 04_deep_learning/02_순전파.py, 03_손실계산.py,
                     05_역전파.py, 06_벡터_입력의_역전파.py

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/04_deep_learning/02_forward_loss_and_backprop.py
"""

import torch
import torch.nn as nn


def forward_pass(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    z = torch.mm(x, w) + b
    return torch.relu(z)


def main() -> None:
    print("=== 1. Forward Pass (Linear + ReLU) ===")
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    w = torch.tensor([[0.5, -0.5], [1.0, 1.0]])
    b = torch.tensor([[1.0, 1.0]])
    out = forward_pass(x, w, b)
    print(f"output:\n{out}")

    print("\n=== 2. Loss Calculation (MSE) ===")
    x_reg = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    y_true = 2 * x_reg + 1
    y_pred = torch.tensor([[2.5], [3.5], [4.5], [5.5]])
    criterion = nn.MSELoss()
    loss = criterion(y_pred, y_true)
    print(f"MSE Loss: {loss.item():.4f}")

    print("\n=== 3. Scalar Backpropagation ===")
    xs = torch.tensor(2.0, requires_grad=True)
    ys = xs**2 + 3 * xs + 4
    ys.backward()
    print(f"y = x^2 + 3x + 4 at x=2 -> dy/dx = {xs.grad.item()} (expected: 7.0)")

    print("\n=== 4. Matrix/Vector Input Backpropagation ===")
    xm = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    ym = (xm**2).sum()
    ym.backward()
    print(f"d(sum(x^2))/dx = 2x:\n{xm.grad}")


if __name__ == "__main__":
    main()

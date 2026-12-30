"""
04_deep_learning / 03_training_loop_linear_model.py
원본 참고 / Original: 04_deep_learning/07_파라미터_업데이트.py, 16_연습1.py (#연습1)

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/04_deep_learning/03_training_loop_linear_model.py
"""

import torch
import torch.nn as nn
import torch.optim as optim


class LinearRegressionModel(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def main() -> None:
    torch.manual_seed(42)

    # True relation: y = 2x + 1
    x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    y_true = 2 * x + 1

    model = LinearRegressionModel(1, 1)
    criterion = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=0.05)

    print("=== Training Linear Regression Model (target: y = 2x + 1) ===")
    for epoch in range(200):
        optimizer.zero_grad()          # 1) 기울기 초기화
        pred = model(x)                # 2) 순전파
        loss = criterion(pred, y_true) # 3) 손실 계산
        loss.backward()                # 4) 역전파
        optimizer.step()               # 5) 파라미터 업데이트

        if (epoch + 1) % 40 == 0 or epoch == 0:
            w = model.linear.weight.item()
            b = model.linear.bias.item()
            print(f"Epoch {epoch+1:3d} | Loss: {loss.item():.6f} | w={w:.4f}, b={b:.4f}")


if __name__ == "__main__":
    main()

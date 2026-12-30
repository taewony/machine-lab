"""
03_pytorch_basics / 10_perceptron_vs_mlp_xor.py
원본 참고 / Original: 03_pytorch_basics/ex_3.57 ~ ex_3.59
수정 사항 / Fix:
- 없는 `../datasets/perceptron.csv` 대신 XOR 진리표 데이터를 내장 생성.
- 단층 퍼셉트론(Single-layer Perceptron)이 XOR을 풀지 못하는 이유와
  다층 퍼셉트론(MLP)이 해결하는 과정을 직접 비교합니다.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/03_pytorch_basics/10_perceptron_vs_mlp_xor.py
"""

import torch
from torch import nn, optim


class SingleLayerPerceptron(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Sequential(nn.Linear(2, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 4),
            nn.Sigmoid(),
            nn.Linear(4, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_and_evaluate(name: str, model: nn.Module, x: torch.Tensor, y: torch.Tensor, epochs: int = 3000) -> None:
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.05)

    for epoch in range(epochs):
        out = model(x)
        loss = criterion(out, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        probs = model(x)
        preds = (probs >= 0.5).float()
        acc = (preds == y).float().mean().item() * 100

    print(f"\n=== {name} (final loss={loss.item():.4f}, accuracy={acc:.1f}%) ===")
    for inp, target, prob, pred in zip(x, y, probs, preds):
        print(
            f"  input={inp.tolist()} | target={int(target.item())} "
            f"| prob={prob.item():.4f} | pred={int(pred.item())}"
        )


def main() -> None:
    torch.manual_seed(42)
    x_xor = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y_xor = torch.tensor([[0.0], [1.0], [1.0], [0.0]])

    train_and_evaluate("Single-Layer Perceptron (cannot solve XOR)", SingleLayerPerceptron(), x_xor, y_xor)
    train_and_evaluate("Multi-Layer Perceptron (solves XOR)", MLP(), x_xor, y_xor)


if __name__ == "__main__":
    main()

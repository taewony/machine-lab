"""
05_pytorch_advanced / 02_weight_initialization.py
원본 참고 / Original: 04_pytorch_advanced/예제 4.03 가중치 초기화 함수 (1).ipynb,
                     예제 4.04 가중치 초기화 함수 (2).ipynb

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/05_pytorch_advanced/02_weight_initialization.py
"""

import torch
from torch import nn


class ManualInitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Sequential(nn.Linear(1, 2), nn.Sigmoid())
        self.fc = nn.Linear(2, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.layer[0].weight)
        nn.init.constant_(self.layer[0].bias, 0.01)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.constant_(self.fc.bias, 0.01)


class ApplyInitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Sequential(nn.Linear(1, 2), nn.Sigmoid())
        self.fc = nn.Linear(2, 1)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.constant_(module.bias, 0.01)
            print(f"  Initialized Linear: {module}")
        else:
            print(f"  Visited module    : {module.__class__.__name__}")


def main() -> None:
    print("=== Method 1: Manual per-layer initialization ===")
    torch.manual_seed(42)
    m1 = ManualInitNet()
    print(f"  layer[0].weight:\n{m1.layer[0].weight.detach()}")
    print(f"  layer[0].bias  : {m1.layer[0].bias.detach()}")

    print("\n=== Method 2: Recursive initialization with model.apply() ===")
    torch.manual_seed(42)
    m2 = ApplyInitNet()
    print(f"  layer[0].weight:\n{m2.layer[0].weight.detach()}")
    print(f"  layer[0].bias  : {m2.layer[0].bias.detach()}")
    print(f"\nIdentical weights? {torch.equal(m1.layer[0].weight, m2.layer[0].weight)}")


if __name__ == "__main__":
    main()

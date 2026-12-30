"""
05_pytorch_advanced / 04_dropout_train_vs_eval.py
원본 참고 / Original: 04_pytorch_advanced/예제 4.08 드롭아웃 적용 방식.ipynb

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/05_pytorch_advanced/04_dropout_train_vs_eval.py
"""

import torch
from torch import nn


class Net(nn.Module):
    def __init__(self, p: float = 0.5):
        super().__init__()
        self.layer1 = nn.Linear(10, 10)
        self.dropout = nn.Dropout(p=p)
        self.layer2 = nn.Linear(10, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)
        x = self.dropout(x)
        x = self.layer2(x)
        return x


def main() -> None:
    torch.manual_seed(42)
    model = Net(p=0.5)
    x = torch.ones(1, 10)

    print("=== model.train() mode (Dropout active -> outputs vary each pass) ===")
    model.train()
    for i in range(3):
        out = model(x)
        print(f"  pass {i+1}: first 5 vals = {out[0, :5].detach().numpy().round(4)}")

    print("\n=== model.eval() mode (Dropout disabled -> identical outputs) ===")
    model.eval()
    with torch.no_grad():
        outs = [model(x) for _ in range(3)]
        for i, out in enumerate(outs):
            print(f"  pass {i+1}: first 5 vals = {out[0, :5].numpy().round(4)}")
        print(f"\nAll eval passes identical? {torch.equal(outs[0], outs[1]) and torch.equal(outs[1], outs[2])}")


if __name__ == "__main__":
    main()

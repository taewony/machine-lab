"""
05_pytorch_advanced / 01_batch_norm.py
원본 참고 / Original: 04_pytorch_advanced/예제 4.01 텐서 초깃값.ipynb,
                     예제 4.02 배치 정규화 수행.ipynb

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/05_pytorch_advanced/01_batch_norm.py
"""

import torch
from torch import nn


def main() -> None:
    x = torch.FloatTensor(
        [
            [-0.6577, -0.5797, 0.6360],
            [0.7392, 0.2145, 1.5230],
            [0.2432, 0.5662, 0.3220],
        ]
    )

    bn = nn.BatchNorm1d(num_features=3)
    y = bn(x)

    print("=== Input x ===")
    print(x)
    print(f"Column means : {x.mean(dim=0).detach().numpy().round(4)}")
    print(f"Column stds  : {x.std(dim=0, unbiased=False).detach().numpy().round(4)}")

    print("\n=== After nn.BatchNorm1d(3) (train mode) ===")
    print(y.detach())
    print(f"Column means : {y.mean(dim=0).detach().numpy().round(4)}  (≈ 0)")
    print(f"Column stds  : {y.std(dim=0, unbiased=False).detach().numpy().round(4)}  (≈ 1)")

    print(f"\nLearned running_mean: {bn.running_mean.detach().numpy().round(4)}")
    print(f"Learned running_var : {bn.running_var.detach().numpy().round(4)}")

    bn.eval()
    with torch.no_grad():
        y_eval = bn(x)
    print("\n=== Eval mode (uses running stats, not batch stats) ===")
    print(y_eval)


if __name__ == "__main__":
    main()

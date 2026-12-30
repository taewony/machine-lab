"""
01_intro / 07_challenge_conditional_autograd.py
원본 참고 / Original: 01_pytorch_intro/15_도전_02.py

학습 목표 / Learning Objectives:
- 런타임 if 분기를 쓰는 PyTorch 동적 계산 그래프(스칼라 입력)를 확인한다.
- 배치/벡터 입력에 대해 torch.where를 사용한 벡터화 조건부 연산과 자동 미분을 비교한다.
- 자동 미분 결과와 이론적 도함수를 시각화하여 검증한다.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/01_intro/07_challenge_conditional_autograd.py --no-show
"""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def conditional_scalar(x: torch.Tensor) -> torch.Tensor:
    """x > 0 -> x^2, x <= 0 -> |x|"""
    if x > 0:
        return x**2
    return torch.abs(x)


def conditional_vectorized(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x > 0, x**2, torch.abs(x))


def complex_conditional(x: torch.Tensor) -> torch.Tensor:
    # 구간별 함수: x<-1: x^3, -1<=x<0: |x|, 0<=x<1: x^2, x>=1: log(x+1)
    result = torch.zeros_like(x)
    conditions = [x < -1, (x >= -1) & (x < 0), (x >= 0) & (x < 1), x >= 1]
    choices = [x**3, torch.abs(x), x**2, torch.log(x + 1)]
    for cond, choice in zip(conditions, choices):
        result = torch.where(cond, choice, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-show", action="store_true", help="Do not open GUI window")
    args = parser.parse_args()

    print("=" * 60)
    print("Challenge 02: Conditional Operations & Dynamic Autograd")
    print("=" * 60)

    print("\n[Method 1] Scalar if/else dynamic graph:")
    for val in [-3.0, -1.0, 0.0, 1.0, 3.0]:
        x = torch.tensor(val, requires_grad=True)
        y = conditional_scalar(x)
        y.backward()
        branch = "x^2" if val > 0 else "|x|"
        print(f"  x={val:4.1f} ({branch:3s}) -> y={y.item():5.2f}, dy/dx={x.grad.item():5.2f}")

    print("\n[Method 2] Vectorized torch.where:")
    x_range = torch.linspace(-3, 3, 200, requires_grad=True)
    y_vec = conditional_vectorized(x_range)
    # sum()을 쓰면 각 원소의 도함수 dy_i/dx_i가 그대로 x_range.grad에 담김
    y_vec.sum().backward()

    x_np = x_range.detach().numpy()
    y_np = y_vec.detach().numpy()
    g_np = x_range.grad.numpy()
    g_theory = np.where(x_np > 0, 2 * x_np, np.where(x_np < 0, -1.0, 0.0))

    print(f"  Max abs error vs theory (excluding x=0): {np.max(np.abs(g_np - g_theory)):.6f}")

    print("\n[Method 3] Piecewise multi-condition function:")
    x_test = torch.linspace(-2, 3, 200, requires_grad=True)
    y_complex = complex_conditional(x_test)
    y_complex.sum().backward()
    for pt in [-1.5, -0.5, 0.5, 1.5]:
        idx = torch.argmin(torch.abs(x_test - pt))
        print(
            f"  x={x_test[idx].item():5.2f} -> f(x)={y_complex[idx].item():6.3f}, "
            f"f'(x)={x_test.grad[idx].item():6.3f}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    axes[0].plot(x_np, y_np, "b-", linewidth=2, label="f(x)")
    axes[0].set_title("Piecewise Function (torch.where)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(x_np, g_np, "r-", linewidth=2, label="Autograd df/dx")
    axes[1].plot(x_np, g_theory, "g--", linewidth=1.8, label="Theoretical")
    axes[1].set_title("Gradient: Autograd vs Theory")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    axes[2].plot(x_test.detach().numpy(), y_complex.detach().numpy(), "b-", label="f(x)")
    axes[2].plot(x_test.detach().numpy(), x_test.grad.numpy(), "r--", label="f'(x)")
    axes[2].set_title("Multi-condition Function & Grad")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    plt.tight_layout()
    out_path = OUTPUT_DIR / "01_conditional_autograd.png"
    plt.savefig(out_path, dpi=120)
    print(f"\nSaved plot to: {out_path}")

    if not args.no_show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close()


if __name__ == "__main__":
    main()

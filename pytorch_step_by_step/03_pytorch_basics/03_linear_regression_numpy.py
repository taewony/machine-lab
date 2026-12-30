"""
03_pytorch_basics / 03_linear_regression_numpy.py
원본 참고 / Original: 03_pytorch_basics/ex_3.11~3.17 단순 선형 회귀(넘파이).py

학습 목표 / Learning Objectives:
- 프레임워크 없이 순수 NumPy로 경사 하강법(Gradient Descent)을 직접 구현한다.
- 참고: MSE = mean((y_hat - y)^2)의 정확한 미분은 `2 * mean(...)` 이지만,
  상수 2는 학습률(learning_rate)에 흡수할 수 있다.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/03_pytorch_basics/03_linear_regression_numpy.py
"""

import numpy as np


def main() -> None:
    x = np.arange(1, 31, dtype=np.float64).reshape(-1, 1)
    y = np.array(
        [
            [0.94], [1.98], [2.88], [3.92], [3.96], [4.55], [5.64], [6.3], [7.44], [9.1],
            [8.46], [9.5], [10.67], [11.16], [14.0], [11.83], [14.4], [14.25], [16.2], [16.32],
            [17.46], [19.8], [18.0], [21.34], [22.0], [22.5], [24.57], [26.04], [21.6], [28.8],
        ]
    )

    weight = 0.0
    bias = 0.0
    learning_rate = 0.0025  # 정확한 기울기(2배) 사용 시 원본 lr=0.005와 동일한 스텝 크기

    print("=== Simple Linear Regression (Pure NumPy) ===")
    for epoch in range(10000):
        y_hat = weight * x + bias
        error = y_hat - y
        cost = (error**2).mean()

        # 정확한 MSE 미분: d(cost)/dw = 2 * mean(error * x), d(cost)/db = 2 * mean(error)
        grad_w = 2.0 * (error * x).mean()
        grad_b = 2.0 * error.mean()

        weight -= learning_rate * grad_w
        bias -= learning_rate * grad_b

        if (epoch + 1) % 2000 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:5d} | Weight: {weight:.4f} | Bias: {bias:.4f} | Cost(MSE): {cost:.4f}")


if __name__ == "__main__":
    main()

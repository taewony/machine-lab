"""
04_deep_learning / 01_pizza_price_and_manual_update.py
원본 참고 / Original: 04_deep_learning/01_피자_가격_예측_모델_y_2x_3.py, 04_역전파.py
수정 사항 / Fix: 원본 04_역전파.py에서 `size` 변수가 정의되지 않아 발생하던 NameError 수정.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/04_deep_learning/01_pizza_price_and_manual_update.py
"""


def pizza_price_model(size: float, weight: float, bias: float) -> float:
    return weight * size + bias


def main() -> None:
    print("=== Pizza Price Model: Intuition for Weight, Bias & Backprop ===")
    weight = 2.0
    bias = 3.0
    size = 5.0
    actual_price = 11.0
    learning_rate = 0.01

    predicted_price = pizza_price_model(size, weight, bias)
    error = predicted_price - actual_price

    print(f"Size         : {size} inches")
    print(f"Predicted    : {predicted_price:.2f} (y = {weight}*{size} + {bias})")
    print(f"Actual       : {actual_price:.2f}")
    print(f"Error        : {error:+.2f} (predicted too high!)")

    # 수동 경사 하강 업데이트 (단순 MSE: 0.5 * (y_hat - y)^2 의 미분)
    new_weight = weight - learning_rate * error * size
    new_bias = bias - learning_rate * error
    new_pred = pizza_price_model(size, new_weight, new_bias)

    print(f"\nUpdated w, b : weight={new_weight:.4f}, bias={new_bias:.4f}")
    print(f"New predicted: {new_pred:.4f} (closer to {actual_price:.2f}!)")


if __name__ == "__main__":
    main()

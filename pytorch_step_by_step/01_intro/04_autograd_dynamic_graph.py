"""
01_intro / 04_autograd_dynamic_graph.py
원본 참고 / Original: 01_pytorch_intro/01_정적_계산_그래프_정의.py,
                     02_동적_계산_그래프_정의.py,
                     03_pytorch_동적_계산_그래프_예제.py,
                     08_연습_1.py

수정 사항 / Improvement:
- 원본은 TensorFlow가 미설치된 환경에서 ImportError가 발생합니다.
- TensorFlow가 설치된 경우에만 비교 실행하고, 없으면 개념 설명과 PyTorch 예제로 안전하게 동작합니다.
- 참고: TF 2.x의 GradientTape도 실제로는 즉시 실행(eager) 기반 동적 그래프입니다.
  TF 1.x의 정적 그래프(Session/Placeholder)와 대비해서 이해하세요.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/01_intro/04_autograd_dynamic_graph.py
"""

import torch


def pytorch_scalar_grad() -> None:
    print("--- 1. PyTorch Scalar Autograd ---")
    x = torch.tensor(2.0, requires_grad=True)
    y = x**2 + 3 * x + 4  # dy/dx = 2x + 3 -> 7.0 at x=2

    print(f"y value (x=2.0) : {y.item()}")
    y.backward()
    print(f"dy/dx (x.grad)  : {x.grad.item()}  (expected: 7.0)")


def pytorch_vector_grad() -> None:
    print("\n--- 2. PyTorch Vector Autograd ---")
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = x * 2
    z = y.sum()  # z = 2*x1 + 2*x2 + 2*x3 -> dz/dx = [2, 2, 2]
    z.backward()
    print(f"x      = {x.detach()}")
    print(f"z      = {z.item()}")
    print(f"x.grad = {x.grad}  (expected: tensor([2., 2., 2.]))")


def optional_tensorflow_comparison() -> None:
    print("\n--- 3. Optional TensorFlow Comparison ---")
    try:
        import tensorflow as tf  # type: ignore

        x = tf.Variable(2.0, name="x")
        with tf.GradientTape() as tape:
            y = x**2 + 3 * x + 4
        grad = tape.gradient(y, x)
        print(f"TensorFlow y    : {y.numpy()}")
        print(f"TensorFlow grad : {grad.numpy()}")
    except ImportError:
        print("TensorFlow is not installed (optional).")
        print("Tip: TF 2.x uses GradientTape (eager/dynamic); TF 1.x used static Session graphs.")
        print("PyTorch builds the graph dynamically on every forward pass (Define-by-Run).")


def main() -> None:
    pytorch_scalar_grad()
    pytorch_vector_grad()
    optional_tensorflow_comparison()


if __name__ == "__main__":
    main()

"""
01_intro / 01_hello_pytorch.py
원본 참고 / Original: 01_pytorch_intro/04_간단한_텐서_생성_및_출력.py, 09_연습_2.py, 10_연습_3.py

학습 목표 / Learning Objectives:
- PyTorch를 임포트하고 첫 번째 텐서를 생성한다.
- 두 텐서의 기본 연산(덧셈, 원소별 곱셈)을 확인한다.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/01_intro/01_hello_pytorch.py
"""

import torch


def main() -> None:
    print("=" * 55)
    print("Hello, PyTorch!")
    print("=" * 55)

    # 1. 간단한 1차원 텐서 생성
    x = torch.tensor([1.0, 2.0, 3.0])
    print(f"Tensor x      : {x}")
    print(f"shape / dtype : {x.shape} / {x.dtype}")

    # 2. 두 텐서의 덧셈과 원소별 곱셈
    a = torch.tensor([1, 2, 3])
    b = torch.tensor([4, 5, 6])
    print("\n--- Basic Element-wise Ops ---")
    print(f"a     = {a}")
    print(f"b     = {b}")
    print(f"a + b = {a + b}")  # 예상: tensor([5, 7, 9])
    print(f"a * b = {a * b}")  # 예상: tensor([4, 10, 18])

    # [실험해보기 / Try it]
    # 1) a, b의 값을 실수([1.0, 2.0, 3.0])로 바꾸고 b / a를 출력해 보세요.
    # 2) torch.tensor([[1, 2], [3, 4]]) 같은 2차원 텐서를 만들어 shape를 확인해 보세요.


if __name__ == "__main__":
    main()

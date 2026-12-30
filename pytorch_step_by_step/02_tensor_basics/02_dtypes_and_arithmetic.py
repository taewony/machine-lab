"""
02_tensor_basics / 02_dtypes_and_arithmetic.py
원본 참고 / Original: 02_tensor_basics/03_텐서의_자료형_바꾸는_대표적_방법.py,
                     04_산술연산.py

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/02_tensor_basics/02_dtypes_and_arithmetic.py
"""

import torch


def dtype_conversions() -> None:
    print("=== 1. Data Type (dtype) Conversions ===")
    int_t = torch.tensor([1, 2, 3], dtype=torch.int32)
    float_t = int_t.float()   # torch.float32
    long_t = int_t.long()     # torch.int64
    double_t = int_t.double() # torch.float64
    to_t = int_t.to(torch.float16)

    for name, t in [
        ("int32", int_t),
        ("float()", float_t),
        ("long()", long_t),
        ("double()", double_t),
        ("to(float16)", to_t),
    ]:
        print(f"  {name:12s} -> {t}, dtype={t.dtype}")


def arithmetic_ops() -> None:
    print("\n=== 2. Element-wise & Scalar Arithmetic ===")
    a = torch.tensor([1, 2, 3])
    b = torch.tensor([4, 5, 6])

    print(f"a + b  = {a + b}")
    print(f"b - a  = {b - a}")
    print(f"a * b  = {a * b}")
    print(f"b / a  = {b / a}  (note: division promotes int to float)")
    print(f"a + 10 = {a + 10}")
    print(f"b * 2  = {b * 2}")

    # 연습: linspace + 스칼라 연산
    x = torch.linspace(0, 1, steps=5)
    print(f"\nlinspace(0,1,5) + 5 = {x + 5}")


def main() -> None:
    dtype_conversions()
    arithmetic_ops()


if __name__ == "__main__":
    main()

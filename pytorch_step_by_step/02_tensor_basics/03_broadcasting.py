"""
02_tensor_basics / 03_broadcasting.py
원본 참고 / Original: 02_tensor_basics/05_브로드캐스팅_broadcasting.py, 21_1_텐서_생성.py

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/02_tensor_basics/03_broadcasting.py
"""

import torch


def main() -> None:
    print("=== Broadcasting Examples ===")

    # 1) (3,) + (1,) -> (3,)
    a = torch.tensor([1, 2, 3])
    b = torch.tensor([10])
    print(f"[1] {tuple(a.shape)} + {tuple(b.shape)} = {a + b}  (shape={tuple((a + b).shape)})")

    # 2) (3, 1) + (3,) -> (3, 3)
    c = torch.tensor([[1], [2], [3]])
    d = torch.tensor([10, 20, 30])
    res = c + d
    print(f"\n[2] {tuple(c.shape)} + {tuple(d.shape)} -> shape={tuple(res.shape)}:\n{res}")

    # 3) Batch bias addition: (batch=2, features=4) + (4,) -> (2, 4)
    x = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    bias = torch.tensor([0.5, 1.0, 1.5, 2.0])
    print(f"\n[3] Batch {tuple(x.shape)} + bias {tuple(bias.shape)}:\n{x + bias}")

    # 4) Broadcasting failure example (caught safely)
    print("\n[4] Incompatible shapes check:")
    try:
        _ = torch.randn(2, 3) + torch.randn(2, 4)
    except RuntimeError as e:
        print(f"  Expected RuntimeError: {e}")


if __name__ == "__main__":
    main()

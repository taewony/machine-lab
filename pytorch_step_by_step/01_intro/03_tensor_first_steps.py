"""
01_intro / 03_tensor_first_steps.py
원본 참고 / Original: 01_pytorch_intro/07_파이토치_첫걸음_-_단계별_실습.py

학습 목표 / Learning Objectives:
- 스칼라(0D), 벡터(1D), 행렬(2D) 텐서를 이해한다.
- 브로드캐스팅, 내적, CPU/GPU 행렬 곱셈 시간 비교, 자동 미분을 한 번에 체험한다.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/01_intro/03_tensor_first_steps.py
"""

import time
import torch


def step1_basic_tensor() -> None:
    print("=" * 55)
    print("Step 1: What is a Tensor?")
    print("=" * 55)

    scalar = torch.tensor(5.0)
    vector = torch.tensor([1.0, 2.0, 3.0])
    matrix = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

    print(f"Scalar (0D) : {scalar}, shape={scalar.shape}, ndim={scalar.dim()}")
    print(f"Vector (1D) : {vector}, shape={vector.shape}, ndim={vector.dim()}")
    print(f"Matrix (2D) :\n{matrix}\nshape={matrix.shape}, ndim={matrix.dim()}\n")


def step2_tensor_operations() -> None:
    print("=" * 55)
    print("Step 2: Tensor Operations & Broadcasting")
    print("=" * 55)

    a = torch.tensor([1.0, 2.0, 3.0])
    b = torch.tensor([4.0, 5.0, 6.0])
    print(f"a + b       = {a + b}")
    print(f"a * b       = {a * b}  (element-wise)")
    print(f"dot(a, b)   = {torch.dot(a, b)}")

    c = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    d = torch.tensor([10.0, 20.0])
    print(f"\nBroadcasting c (2,2) + d (2,):\n{c + d}\n")


def step3_gpu_acceleration() -> None:
    print("=" * 55)
    print("Step 3: CPU vs GPU Matrix Multiplication")
    print("=" * 55)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    size = 1000
    a_cpu = torch.randn(size, size)
    b_cpu = torch.randn(size, size)

    start = time.perf_counter()
    _ = torch.matmul(a_cpu, b_cpu)
    cpu_time = time.perf_counter() - start
    print(f"CPU ({size}x{size}) : {cpu_time:.4f} s")

    if torch.cuda.is_available():
        a_gpu = a_cpu.to(device)
        b_gpu = b_cpu.to(device)
        # 워밍업(CUDA 커널 초기화 시간 제외)
        _ = torch.matmul(a_gpu, b_gpu)
        torch.cuda.synchronize()

        start = time.perf_counter()
        _ = torch.matmul(a_gpu, b_gpu)
        torch.cuda.synchronize()
        gpu_time = time.perf_counter() - start
        print(f"GPU ({size}x{size}) : {gpu_time:.4f} s")
        print(f"Speedup          : {cpu_time / gpu_time:.1f}x")
    else:
        print("CUDA not available; skipped GPU timing.")
    print()


def step4_dynamic_graph() -> None:
    print("=" * 55)
    print("Step 4: Autograd (Dynamic Computational Graph)")
    print("=" * 55)

    x = torch.tensor(2.0, requires_grad=True)
    y = x**2 + 3 * x + 1
    y.backward()

    print("Function : y = x^2 + 3x + 1")
    print(f"At x = {x.item()} -> y = {y.item()}, dy/dx = {x.grad.item()}")
    print("Exact derivative: dy/dx = 2x + 3 = 2(2) + 3 = 7\n")


def main() -> None:
    step1_basic_tensor()
    step2_tensor_operations()
    step3_gpu_acceleration()
    step4_dynamic_graph()
    print("Stage 1 quick tour complete!")


if __name__ == "__main__":
    main()

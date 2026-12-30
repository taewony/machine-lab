"""
02_tensor_basics / 07_challenge_matmul_and_race.py
원본 참고 / Original: 02_tensor_basics/20_cpu에서의_행렬_곱셈_수행.py,
                     21_1_텐서_생성.py, 24_도전02.py
수정 사항 / Improvement:
- GTX 1060 3GB 등 저용량 GPU/CPU에서도 빠르게 실행되도록 기본 최대 크기를 2000으로 조정.
- --sizes 옵션으로 5000, 10000 등 더 큰 행렬도 테스트 가능.
- torch.dot / mm / bmm / matmul 차원별 동작 비교 추가.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/02_tensor_basics/07_challenge_matmul_and_race.py
  uv run --no-sync python torch_lab/pytorch_step_by_step/02_tensor_basics/07_challenge_matmul_and_race.py --sizes 100 500 1000 2000
"""

import argparse
import time

import torch


def matmul_family_demo() -> None:
    print("=== 1. PyTorch MatMul Family ===")
    a1 = torch.randn(3)
    b1 = torch.randn(3)
    print(f"dot (1D x 1D)       : {tuple(a1.shape)} · {tuple(b1.shape)} -> {tuple(torch.dot(a1, b1).shape)}")

    m = torch.randn(4, 3)
    v = torch.randn(3)
    print(f"mv  (2D x 1D)       : {tuple(m.shape)} @ {tuple(v.shape)} -> {tuple(torch.mv(m, v).shape)}")

    m1 = torch.randn(2, 3)
    m2 = torch.randn(3, 5)
    print(f"mm  (2D x 2D strict): {tuple(m1.shape)} @ {tuple(m2.shape)} -> {tuple(torch.mm(m1, m2).shape)}")

    bm1 = torch.randn(8, 2, 3)
    bm2 = torch.randn(8, 3, 5)
    print(f"bmm (3D x 3D strict): {tuple(bm1.shape)} @ {tuple(bm2.shape)} -> {tuple(torch.bmm(bm1, bm2).shape)}")

    g1 = torch.randn(8, 1, 16, 64)
    g2 = torch.randn(4, 64, 32)
    print(f"matmul (broadcast)  : {tuple(g1.shape)} @ {tuple(g2.shape)} -> {tuple(torch.matmul(g1, g2).shape)}")


def performance_race(sizes: list[int]) -> None:
    print("\n=== 2. Challenge 02: CPU vs GPU Matrix Multiplication Race ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"CUDA available: {torch.cuda.is_available()} (device={device})")

    for size in sizes:
        a = torch.randn(size, size)
        b = torch.randn(size, size)

        start = time.perf_counter()
        _ = torch.matmul(a, b)
        cpu_time = time.perf_counter() - start

        if torch.cuda.is_available():
            a_gpu = a.to(device)
            b_gpu = b.to(device)
            _ = torch.matmul(a_gpu, b_gpu)  # 워밍업
            torch.cuda.synchronize()

            start = time.perf_counter()
            _ = torch.matmul(a_gpu, b_gpu)
            torch.cuda.synchronize()
            gpu_time = time.perf_counter() - start

            print(
                f"  {size:4d}x{size:<4d} | CPU: {cpu_time*1000:8.2f} ms | "
                f"GPU: {gpu_time*1000:8.2f} ms | Speedup: {cpu_time/gpu_time:6.2f}x"
            )
        else:
            print(f"  {size:4d}x{size:<4d} | CPU: {cpu_time*1000:8.2f} ms | GPU: N/A")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 500, 1000, 2000])
    args = parser.parse_args()

    matmul_family_demo()
    performance_race(args.sizes)


if __name__ == "__main__":
    main()

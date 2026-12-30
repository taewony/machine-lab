"""
01_intro / 06_challenge_cpu_vs_gpu_benchmark.py
원본 참고 / Original: 01_pytorch_intro/14_도전_01.py

학습 목표 / Learning Objectives:
- 행렬 크기에 따른 CPU vs GPU 행렬 곱셈(matmul) 성능을 정확하게 측정한다.
- GPU 워밍업(warmup)과 torch.cuda.synchronize()가 왜 필요한지 이해한다.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/01_intro/06_challenge_cpu_vs_gpu_benchmark.py --no-show
"""

import argparse
from pathlib import Path
import time

import matplotlib
import matplotlib.pyplot as plt
import torch

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def benchmark(sizes: list[int], show: bool) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 60)
    print("Challenge 01: CPU vs GPU Matrix Multiplication Benchmark")
    print(f"Device: {device}")
    print("=" * 60)

    cpu_times: list[float] = []
    gpu_times: list[float | None] = []

    for size in sizes:
        a = torch.randn(size, size)
        b = torch.randn(size, size)
        iters = max(5, int(10000 / max(size, 100)))

        # CPU 워밍업 + 측정
        _ = torch.matmul(a, b)
        start = time.perf_counter()
        for _ in range(iters):
            _ = torch.matmul(a, b)
        cpu_t = (time.perf_counter() - start) / iters
        cpu_times.append(cpu_t)

        if torch.cuda.is_available():
            a_g = a.to(device)
            b_g = b.to(device)
            for _ in range(5):
                _ = torch.matmul(a_g, b_g)
            torch.cuda.synchronize()

            start = time.perf_counter()
            for _ in range(iters):
                _ = torch.matmul(a_g, b_g)
            torch.cuda.synchronize()
            gpu_t = (time.perf_counter() - start) / iters
            gpu_times.append(gpu_t)
            speedup = cpu_t / gpu_t if gpu_t > 0 else float("inf")
            print(f"{size:4d}x{size:<4d} | CPU: {cpu_t*1000:8.3f} ms | GPU: {gpu_t*1000:8.3f} ms | Speedup: {speedup:6.2f}x")
        else:
            gpu_times.append(None)
            print(f"{size:4d}x{size:<4d} | CPU: {cpu_t*1000:8.3f} ms | GPU: N/A")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(11, 4.5))

    plt.subplot(1, 2, 1)
    plt.plot(sizes, [t * 1000 for t in cpu_times], "o-", label="CPU")
    if torch.cuda.is_available():
        plt.plot(sizes, [t * 1000 for t in gpu_times if t is not None], "s-", label="GPU")
    plt.xlabel("Matrix Size (N x N)")
    plt.ylabel("Time per MatMul (ms)")
    plt.title("CPU vs GPU Matrix Multiplication")
    plt.yscale("log")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(1, 2, 2)
    if torch.cuda.is_available():
        speedups = [c / g for c, g in zip(cpu_times, gpu_times) if g is not None and g > 0]
        plt.bar([f"{s}x{s}" for s in sizes], speedups, color="steelblue")
        plt.xlabel("Matrix Size")
        plt.ylabel("Speedup (CPU / GPU)")
        plt.title("GPU Speedup")
        plt.grid(True, axis="y", alpha=0.3)
    else:
        plt.text(0.5, 0.5, "No CUDA GPU available", ha="center", va="center", transform=plt.gca().transAxes)
        plt.axis("off")

    plt.tight_layout()
    out_path = OUTPUT_DIR / "01_cpu_vs_gpu_benchmark.png"
    plt.savefig(out_path, dpi=120)
    print(f"\nSaved benchmark chart to: {out_path}")

    if show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-show", action="store_true", help="Do not open GUI window")
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 300, 500, 800, 1000])
    args = parser.parse_args()
    benchmark(args.sizes, show=not args.no_show)


if __name__ == "__main__":
    main()

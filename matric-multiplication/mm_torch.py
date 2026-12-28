import time
import torch

# 행렬 크기 설정 (N x N)
N = 4096
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"사용 장치: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})\n")

# 벤치마크 함수 (GPU 동기화 포함)
def benchmark_gpu(fn, a, b, warmup=10, iters=50):
    for _ in range(warmup):
        fn(a, b)
    torch.cuda.synchronize()
    
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    
    start.record()
    for _ in range(iters):
        fn(a, b)
    end.record()
    torch.cuda.synchronize()
    
    avg_ms = start.elapsed_time(end) / iters
    # 행렬 곱셈의 FLOPs = 2 * N^3
    tflops = (2 * (N ** 3)) / (avg_ms * 1e-3) / 1e12
    return avg_ms, tflops

# ---------------------------------------------------------
# Level 0: 순수 Python 루프 (너무 느리므로 128x128 크기로 축소 측정 후 비례 추정)
# ---------------------------------------------------------
N_small = 128
a_small = torch.randn(N_small, N_small).tolist()
b_small = torch.randn(N_small, N_small).tolist()

t0 = time.perf_counter()
res = [[sum(a_small[i][k] * b_small[k][j] for k in range(N_small)) for j in range(N_small)] for i in range(N_small)]
t1 = time.perf_counter()
est_ms = (t1 - t0) * 1000 * ((N / N_small) ** 3)
print(f"[Level 0] Python Loop (추정치) : {est_ms:10.2f} ms")

# ---------------------------------------------------------
# Level 1: CPU PyTorch (FP32)
# ---------------------------------------------------------
a_cpu = torch.randn(N, N, dtype=torch.float32)
b_cpu = torch.randn(N, N, dtype=torch.float32)

_ = torch.matmul(a_cpu, b_cpu) # 웜업
t0 = time.perf_counter()
_ = torch.matmul(a_cpu, b_cpu)
t1 = time.perf_counter()
cpu_ms = (t1 - t0) * 1000
print(f"[Level 1] CPU Matmul (FP32)    : {cpu_ms:10.2f} ms")

if device == "cuda":
    a_gpu = a_cpu.to(device)
    b_gpu = b_cpu.to(device)

    # ---------------------------------------------------------
    # Level 2: GPU 기본 연산 (순수 FP32 - TF32 비활성화)
    # ---------------------------------------------------------
    torch.backends.cuda.matmul.allow_tf32 = False
    ms, tflops = benchmark_gpu(torch.matmul, a_gpu, b_gpu)
    print(f"[Level 2] GPU Pure FP32        : {ms:10.3f} ms | {tflops:6.2f} TFLOPS")

    # ---------------------------------------------------------
    # Level 3-A: GPU Tensor Core (TF32 활성화 - Ampere 이상 아키텍처)
    # ---------------------------------------------------------
    torch.backends.cuda.matmul.allow_tf32 = True
    ms, tflops = benchmark_gpu(torch.matmul, a_gpu, b_gpu)
    print(f"[Level 3-A] GPU TF32           : {ms:10.3f} ms | {tflops:6.2f} TFLOPS")

    # ---------------------------------------------------------
    # Level 3-B: GPU Mixed Precision / 반정밀도 (FP16 / BF16)
    # ---------------------------------------------------------
    a_fp16 = a_gpu.half()
    b_fp16 = b_gpu.half()
    ms, tflops = benchmark_gpu(torch.matmul, a_fp16, b_fp16)
    print(f"[Level 3-B] GPU FP16           : {ms:10.3f} ms | {tflops:6.2f} TFLOPS")

    # ---------------------------------------------------------
    # Level 4: torch.compile + 커널 퓨전 (Matmul + Bias + ReLU)
    # ---------------------------------------------------------
    bias = torch.randn(N, device=device, dtype=torch.float16)
    
    def fused_op(x, y):
        return torch.relu(torch.matmul(x, y) + bias)

    compiled_op = torch.compile(fused_op)
    ms_uncompiled, _ = benchmark_gpu(fused_op, a_fp16, b_fp16)
    ms_compiled, tflops_compiled = benchmark_gpu(compiled_op, a_fp16, b_fp16)
    print(f"[Level 4-A] Uncompiled Fused   : {ms_uncompiled:10.3f} ms")
    print(f"[Level 4-B] Compiled (Triton)  : {ms_compiled:10.3f} ms | {tflops_compiled:6.2f} TFLOPS")

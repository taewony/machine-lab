# PyTorch 행렬 곱셈(Matrix Multiplication) 최적화

> 수준에 따른 성능 차이를 명확히 비교하려면 연산 장치(CPU vs GPU), 정밀도(Precision), 컴파일러 최적화(torch.compile)를 단계별로 나누어 벤치마킹하는 것이 가장 좋습니다. 가장 직관적인 비교를 위해 5단계 최적화 레벨과 벤치마크 코드를 구성했습니다.

## 1. 수준별 행렬 곱셈 최적화 5단계


| 단계 | 구현 방식 | 핵심 최적화 원리 | 기대 성능 |
| :--- | :--- | :--- | :--- |
| **Level 0** | Python 중첩 루프 (`for`) | 인터프리터 오버헤드, 캐시 미스, 단일 스레드 실행 | 매우 느림 (기준점) |
| **Level 1** | CPU 내장 연산 (`torch.matmul`) | C++ 백엔드(MKL/OpenBLAS) 및 SIMD 벡터화, 멀티스레딩 | 빠름 |
| **Level 2** | GPU 기본 연산 (`FP32`) | 수천 개의 CUDA 코어를 활용한 대규모 병렬 연산 | 매우 빠름 |
| **Level 3** | GPU Tensor Core (`TF32` / `FP16`) | 전용 행렬 연산 하드웨어(Tensor Core) 가속 및 메모리 대역폭 절약 | 극대화 |
| **Level 4** | 그래프 컴파일 (`torch.compile`) | 커널 퓨전(Kernel Fusion) 및 메모리 접근 패턴 최적화 | 최고 수준 |


1. 수준별 행렬 곱셈 최적화 5단계스프레드시트로 내보내기

2. 수준별 성능 측정 벤치마크 코드

아래 코드는 GPU 환경에서 각 단계의 실행 시간(ms)과 연산 성능(TFLOPS)을 정확히 측정합니다. (torch.cuda.Event를 사용해 비동기 GPU 연산 시간을 오차 없이 잽니다.)
```
python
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
```

## 3. 실험 시 관찰할 핵심 포인트

- 정밀도 변화의 위력 (Level 2 → Level 3): NVIDIA Ampere(RTX 30시리즈) 이상 GPU에서는 allow_tf32 = True 설정 하나만으로도 FP32 대비 속도가 2~4배 빨라집니다. FP16이나 BF16으로 낮추면 메모리 대역폭 병목이 줄어들어 TFLOPS가 급상승합니다.
- torch.compile의 진가 (Level 4): 단순 행렬 곱셈 하나만 호출할 때는 이미 최적화된 cuBLAS 라이브러리를 쓰기 때문에 torch.compile의 차이가 적습니다. 하지만 행렬 곱셈 뒤에 덧셈(Bias)이나 활성화 함수(ReLU/GELU)가 붙을 때는 메모리 왕복을 줄여주는 커널 퓨전 덕분에 유의미한 속도 향상이 나타납니다.
- 워밍업(Warmup)의 중요성: GPU 초기화 및 torch.compile의 첫 실행에는 컴파일 시간이 포함되므로, 반드시 측정 루프 전에 여러 번 미리 실행(Warmup)해야 순수 연산 속도를 비교할 수 있습니다.

> 특정 방향에 맞춰 예제를 더 심화해 드릴 수 있습니다.

- 커스텀 커널 구현: Triton이나 CUDA로 타일링(Tiling)과 공유 메모리(Shared Memory) 최적화를 직접 구현해 단계별로 비교하는 방법
- 실제 모델 적용: 단순 행렬 곱셈이 아닌 Transformer의 Linear/Attention 레이어 단위로 torch.amp(자동 혼합 정밀도)와 FP8 양자화까지 적용해 비교하는 코드
- 프로파일링 분석: torch.profiler를 사용해 각 단계의 GPU 메모리 대역폭 병목과 커널 실행 시간을 시각화하는 방법

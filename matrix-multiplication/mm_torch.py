import sys
import time
import torch

# 행렬 크기 설정 (N x N). 두 GPU를 비교할 수 있도록 같은 값을 사용
N = 4096

# GPU 아키텍처별 실행 설정 (키: compute capability의 major 버전)
PROFILES = {
    6: {"name": "Pascal (GTX 10 시리즈)", "iters": 20, "warmup": 3,
        "tf32": False, "bf16": False, "compile": False},
    12: {"name": "Blackwell (RTX 50 시리즈)", "iters": 50, "warmup": 10,
         "tf32": True, "bf16": True, "compile": True},
}
# 그 밖의 GPU는 보수적인 설정으로 실행
DEFAULT_PROFILE = {"name": "기타 GPU", "iters": 20, "warmup": 3,
                   "tf32": False, "bf16": False, "compile": False}

DEVICE = "cuda"


def detect_profile():
    """GPU를 감지해 설정을 고른다. GPU가 없으면 None."""
    if not torch.cuda.is_available():
        print("사용 장치: CPU\n")
        return None

    major, minor = torch.cuda.get_device_capability(0)
    memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    profile = PROFILES.get(major, DEFAULT_PROFILE)
    print(f"사용 장치: {torch.cuda.get_device_name(0)} ({memory_gb:.1f} GB, sm_{major}{minor})")
    print(f"적용 설정: {profile['name']}")
    print(f"PyTorch  : {torch.__version__}\n")

    # 설치된 PyTorch 빌드가 이 GPU를 지원하는지 확인
    # (같은 major이고 minor가 GPU 이하인 커널이 있어야 함)
    archs = [a[3:] for a in torch.cuda.get_arch_list() if a.startswith("sm_")]
    supported = any(a.isdigit() and int(a) // 10 == major and int(a) % 10 <= minor
                    for a in archs)
    if not supported:
        sys.exit(f"이 PyTorch 빌드는 sm_{major}{minor}를 지원하지 않습니다.\n"
                 "GTX 1060은 cu126, RTX 5070은 cu132 빌드를 설치하세요.")
    return profile


def benchmark_gpu(fn, a, b, profile):
    """GPU 동기화를 포함한 벤치마크: (평균 ms, TFLOPS)"""
    for _ in range(profile["warmup"]):
        fn(a, b)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(profile["iters"]):
        fn(a, b)
    end.record()
    torch.cuda.synchronize()

    avg_ms = start.elapsed_time(end) / profile["iters"]
    # 행렬 곱셈의 FLOPs = 2 * N^3
    tflops = (2 * (N ** 3)) / (avg_ms * 1e-3) / 1e12
    return avg_ms, tflops


def report(label, fn, a, b, profile):
    ms, tflops = benchmark_gpu(fn, a, b, profile)
    print(f"{label:<31}: {ms:10.3f} ms | {tflops:6.2f} TFLOPS")


def main():
    profile = detect_profile()

    # Level 0: 순수 Python 루프 (128x128로 측정 후 비례 추정)
    N_small = 128
    a_small = torch.randn(N_small, N_small).tolist()
    b_small = torch.randn(N_small, N_small).tolist()

    t0 = time.perf_counter()
    _ = [[sum(a_small[i][k] * b_small[k][j] for k in range(N_small))
          for j in range(N_small)] for i in range(N_small)]
    t1 = time.perf_counter()
    est_ms = (t1 - t0) * 1000 * ((N / N_small) ** 3)
    print(f"[Level 0] Python Loop (추정치) : {est_ms:10.2f} ms")

    # Level 1: CPU PyTorch (FP32)
    a_cpu = torch.randn(N, N, dtype=torch.float32)
    b_cpu = torch.randn(N, N, dtype=torch.float32)

    _ = torch.matmul(a_cpu, b_cpu)  # 웜업
    t0 = time.perf_counter()
    _ = torch.matmul(a_cpu, b_cpu)
    t1 = time.perf_counter()
    print(f"[Level 1] CPU Matmul (FP32)    : {(t1 - t0) * 1000:10.2f} ms")

    if profile is None:
        return

    a_gpu = a_cpu.to(DEVICE)
    b_gpu = b_cpu.to(DEVICE)

    # Level 2: GPU 순수 FP32 (TF32 비활성화)
    torch.backends.cuda.matmul.allow_tf32 = False
    report("[Level 2] GPU Pure FP32", torch.matmul, a_gpu, b_gpu, profile)

    # Level 3-A: TF32 (Tensor Core가 있는 Ampere 이상)
    if profile["tf32"]:
        torch.backends.cuda.matmul.allow_tf32 = True
        report("[Level 3-A] GPU TF32", torch.matmul, a_gpu, b_gpu, profile)
    else:
        print("[Level 3-A] GPU TF32           : 건너뜀 (이 설정에서는 사용 안 함)")

    # Level 3-B: 반정밀도 FP16 (Pascal은 Tensor Core가 없어 빨라지지 않을 수 있음)
    a_fp16 = a_gpu.half()
    b_fp16 = b_gpu.half()
    report("[Level 3-B] GPU FP16", torch.matmul, a_fp16, b_fp16, profile)

    # Level 3-C: BF16
    if profile["bf16"]:
        report("[Level 3-C] GPU BF16", torch.matmul,
               a_gpu.bfloat16(), b_gpu.bfloat16(), profile)

    # Level 4: 커널 퓨전 (Matmul + Bias + ReLU)
    bias = torch.randn(N, device=DEVICE, dtype=torch.float16)

    def fused_op(x, y):
        return torch.relu(torch.matmul(x, y) + bias)

    report("[Level 4-A] Uncompiled Fused", fused_op, a_fp16, b_fp16, profile)

    if not profile["compile"]:
        print("[Level 4-B] Compiled           : 건너뜀 (이 설정에서는 사용 안 함)")
        return

    # torch.compile은 첫 호출 때 컴파일하며, Windows에서는 도구가 없으면 실패할 수 있음
    # try:
    #     report("[Level 4-B] Compiled", torch.compile(fused_op), a_fp16, b_fp16, profile)
    # except Exception as e:
    #     print(f"[Level 4-B] Compiled           : 실패 ({type(e).__name__})")
    #     print("    " + str(e).strip().split("\n")[0])


if __name__ == "__main__":
    main()
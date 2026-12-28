# PyTorch 행렬 곱셈(Matrix Multiplication) 최적화

> 연산 장치(CPU / GPU), 정밀도(Precision), 컴파일러 최적화(`torch.compile`)를 단계별로 바꿔 가며 4096 × 4096 행렬 곱셈의 성능을 비교합니다.

## 1. 최적화 단계

| 단계 | 구현 방식 | 핵심 원리 |
| :--- | :--- | :--- |
| **Level 0** | Python 중첩 루프 | 비교 기준. 원소마다 인터프리터가 동작하고 한 스레드만 사용 |
| **Level 1** | CPU `torch.matmul` | C++ BLAS 라이브러리, SIMD 벡터화, 멀티스레딩 |
| **Level 2** | GPU `FP32` | 다수의 CUDA 코어로 병렬 연산 (GTX 1060 3GB는 1,152개) |
| **Level 3** | GPU `TF32` / `FP16` / `BF16` | 정밀도를 낮춤. 지원 GPU에서는 Tensor Core로 가속 |
| **Level 4** | `torch.compile` | 여러 연산을 묶어 새 코드를 생성 (kernel fusion) |

단계 번호가 높다고 항상 빠른 것은 아닙니다. **GPU 세대와 연산의 종류**에 따라 효과가 다릅니다.

## 2. 측정 결과: GTX 1060 3GB

환경: Windows, Pascal (`sm_61`), PyTorch 2.14.1+cu126, N = 4096

| 단계 | 시간 (ms) | TFLOPS | 비교 |
| :--- | ---: | ---: | :--- |
| Level 0: Python 루프 (추정) | 5,769,045.60 | 약 0.00002 | 약 96분 |
| Level 1: CPU FP32 | 500.91 | 약 0.27 | Level 0 대비 약 11,500배 |
| Level 2: GPU FP32 | 42.062 | 3.27 | CPU 대비 약 11.9배 |
| Level 3-A: GPU TF32 | 건너뜀 | - | Tensor Core 없음 |
| Level 3-B: GPU FP16 | 37.698 | 3.65 | FP32 대비 약 1.12배 |
| Level 4-A: FP16 + Bias + ReLU | 38.672 | 3.55 | 3-B보다 약 0.97 ms 추가 |
| Level 4-B: Compiled | 건너뜀 | - | Triton 미지원 GPU |

CPU의 TFLOPS와 배수는 측정 시간으로 계산한 값입니다. RTX 5070은 아직 측정 결과가 없습니다.

### 결과 해석

- **GPU의 효과가 가장 큽니다.** CPU에서 GPU로 옮기는 것만으로 약 11.9배 빨라졌습니다.
- **GPU FP32는 사양에 가까운 성능입니다.** 부스트 클럭 기준 이론값은 약 3.9 TFLOPS(1,152 × 2 × 1.708 GHz)이며, 측정값은 그 약 83%입니다. 실제 클럭은 실행 중에 달라집니다.
- **FP16의 이득은 작습니다.** Pascal에는 Tensor Core가 없습니다. 메모리 사용량은 절반이 되지만 속도가 두 배가 되지는 않습니다.
- **Level 4-A는 퓨전된 결과가 아닙니다.** 컴파일하지 않은 PyTorch는 matmul, 덧셈, ReLU를 차례로 실행합니다. 늘어난 약 0.97 ms는 뒤의 두 연산에 해당하는 비용으로 볼 수 있습니다. TFLOPS는 matmul의 연산량만 계산합니다.
- **Level 0은 추정치입니다.** 128 × 128을 측정해 32³배 한 값이므로 대략의 크기로만 보세요.

## 3. Triton과 torch.compile

### torch.compile이란?

PyTorch 2.x의 **JIT(Just-In-Time) 컴파일러**입니다. 함수나 모델을 감싸면, 처음 실행할 때 연산 흐름을 분석해 최적화된 코드를 만듭니다.

```python
compiled_op = torch.compile(fused_op)   # 아직 컴파일하지 않음
y = compiled_op(a, b)                   # 첫 호출: 컴파일 + 실행
y = compiled_op(a, b)                   # 이후: 만들어 둔 코드를 재사용
```

| 구성 요소 | 하는 일 |
| :--- | :--- |
| TorchDynamo | Python 코드에서 PyTorch 연산을 그래프로 추출 |
| AOTAutograd | 학습에 필요한 역전파 그래프까지 준비 |
| TorchInductor | 그래프를 실제 코드로 생성 (GPU는 주로 Triton, CPU는 C++) |

**Kernel fusion 예시** (`relu(a @ b + bias)`)

```text
컴파일 전: [matmul] → 메모리 → [+ bias] → 메모리 → [ReLU] → 메모리
컴파일 후: [matmul] → 메모리 → [+ bias, ReLU]      → 메모리
```

큰 matmul은 보통 NVIDIA의 최적화 라이브러리 **cuBLAS**가 그대로 처리하고, 뒤의 원소별 연산이 묶입니다. 그래서 이 예제처럼 matmul이 대부분의 시간을 차지하면 전체 향상 폭은 작을 수 있습니다.

### Triton이란?

OpenAI가 시작한 **GPU 커널용 프로그래밍 언어이자 컴파일러**입니다. Python 문법으로 작성하며, CUDA C++보다 적은 코드로 타일(블록) 단위 병렬 연산을 표현합니다. NVIDIA의 *Triton Inference Server*와는 이름만 같은 다른 제품입니다.

```python
import triton
import triton.language as tl

@triton.jit
def relu_add_kernel(x_ptr, bias_ptr, out_ptr, n, BLOCK: tl.constexpr):
    # Each program instance handles one block of elements
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    bias = tl.load(bias_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, tl.maximum(x + bias, 0.0), mask=mask)
```

위 코드는 개념 설명용이며 GTX 1060에서는 실행할 수 없습니다.

| 구분 | torch.compile | Triton |
| :--- | :--- | :--- |
| 역할 | PyTorch 코드를 자동 최적화 | GPU 커널을 작성하고 컴파일 |
| 사용자가 하는 일 | 함수나 모델을 감쌈 | 블록 단위 연산을 직접 작성 |
| 관계 | GPU 코드 생성에 Triton을 사용 | torch.compile 없이도 사용 가능 |

### 실행 환경

- 공식 Triton은 NVIDIA GPU의 `sm_80` 이상을 지원합니다. **GTX 1060(`sm_61`)은 대상이 아닙니다.**
- RTX 5070(`sm_120`)은 GPU 조건은 맞지만, **Windows에서는 `triton-windows` 패키지**를 PyTorch 버전에 맞춰 설치해야 할 수 있습니다. 컴파일에 실패하면 스크립트는 오류를 표시하고 종료합니다.

## 4. 벤치마크 코드 (mm_torch.py)

GPU 아키텍처를 감지해 설정을 자동으로 고릅니다. `torch.cuda.Event`로 GPU에서 걸린 시간을 측정합니다.

```powershell
uv run python .\mm_torch.py
```

```python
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
    try:
        report("[Level 4-B] Compiled", torch.compile(fused_op), a_fp16, b_fp16, profile)
    except Exception as e:
        print(f"[Level 4-B] Compiled           : 실패 ({type(e).__name__})")
        print("    " + str(e).strip().split("\n")[0])


if __name__ == "__main__":
    main()
```

## 5. 실험할 때 주의할 점

- **Warmup:** 첫 실행에는 초기화와 컴파일 시간이 섞이므로, 측정 전에 여러 번 실행합니다.
- **동기화:** GPU 연산은 비동기로 진행됩니다. `synchronize()`나 `torch.cuda.Event` 없이 `time.perf_counter()`만 쓰면 시간이 잘못 측정됩니다.
- **CPU 측정:** 이 코드는 CPU를 한 번만 측정합니다. 정확히 비교하려면 여러 번 측정해 중앙값을 사용하세요.
- **정밀도:** 낮은 정밀도는 결과 오차가 커집니다. FP16은 값이 넘칠 수 있으므로 속도와 정확도를 함께 확인합니다.
- **TF32:** 지원 GPU에서 `allow_tf32 = True`로 빨라질 수 있지만, 향상 폭은 GPU와 연산에 따라 다릅니다.

## 6. 확인 문제

1. GTX 1060에서 FP16이 두 배 빨라지지 않은 이유는 무엇인가요?
2. Level 4-A를 "퓨전 결과"라고 부를 수 없는 이유는 무엇인가요?
3. N을 512로 줄이면 CPU와 GPU의 차이는 어떻게 될까요? 예상한 뒤 측정해 보세요.

---

Windows에서의 패키지 이름과 torch 2.16에 맞는 버전을 확인하겠습니다.

**아니요. Windows에서는 `triton`이 아니라 `triton-windows`를 설치해야 합니다.** 공식 `triton` 패키지는 Windows용이 아닙니다.

RTX 5070 PC의 프로젝트 폴더에서 실행하세요.

```powershell
uv add triton-windows
uv pip show triton-windows torch
uv run python .\mm_torch.py
```

**버전 짝을 확인하세요.** Triton은 PyTorch 버전마다 맞는 버전이 있습니다.

| PyTorch | triton-windows |
|---|---|
| 2.14 | 3.8 |
| 2.15 | 3.9 |
| 2.16 | 3.10으로 예상하지만 확인하지 못함 |

설치된 버전이 3.10이면 그대로 실행해 보세요. 3.9가 설치되면 PyTorch 2.15에서만 동작이 보장되므로 2.16에서는 실패할 수 있습니다.

**실행 전 확인**
- PyTorch가 **cu132 빌드**여야 합니다. 저장소 설정이 아직 cu126이면 먼저 바꾸세요.
- CUDA Toolkit이나 C 컴파일러는 보통 따로 필요 없습니다. Triton wheel에 함께 들어 있습니다.
- GTX 1060에는 필요 없는 패키지이므로, 두 PC가 저장소를 함께 쓴다면 이 변경은 commit하지 않는 것이 좋습니다.

**성공 확인:** `[Level 4-B] Compiled` 줄에 시간과 TFLOPS가 나오면 컴파일이 동작한 것입니다. 첫 실행은 컴파일 때문에 조금 더 걸립니다. `실패`가 표시되면 오류 메시지와 `uv pip show` 결과를 보내 주세요.

이 예제는 matmul이 대부분의 시간을 차지하므로, 컴파일에 성공해도 4-A보다 크게 빨라지지는 않을 수 있습니다.
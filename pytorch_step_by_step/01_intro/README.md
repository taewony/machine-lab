# 1단계: PyTorch 소개와 첫걸음 (`01_intro`)

> **English version:** [README.en.md](README.en.md)  
> 원본 폴더: [`torch_lab/01_pytorch_intro/`](../../01_pytorch_intro/)

이 단계에서는 PyTorch 개발 환경을 확인하고, **텐서(Tensor)**, **동적 계산 그래프(Autograd)**, **CPU vs GPU 연산 속도 차이**를 단계별로 체험합니다.

## 실행 방법

프로젝트 루트(`d:\builds\machine-lab`)에서 실행하세요.

```powershell
uv run --no-sync python torch_lab/pytorch_step_by_step/01_intro/01_hello_pytorch.py
```

> 참고: 현재 루트 `pyproject.toml`은 `uv_build` 패키지 구조(`src/machine_lab/__init__.py`)를 기대하므로, 일반 `uv run python` 대신 `--no-sync` (또는 `--no-project`) 옵션을 사용합니다.

## 실습 순서

| 순서 | 파일명 | 핵심 개념 | 원본 매핑 |
|---|---|---|---|
| 1 | `01_hello_pytorch.py` | 첫 텐서 생성, 덧셈·원소별 곱셈 | 04, 09, 10 |
| 2 | `02_device_and_gpu_check.py` | PyTorch 버전, CUDA/MPS/CPU 자동 감지 | 06 (버그 수정), 11 |
| 3 | `03_tensor_first_steps.py` | 0D/1D/2D 텐서, 브로드캐스팅, GPU 가속, Autograd | 07 |
| 4 | `04_autograd_dynamic_graph.py` | 스칼라/벡터 자동 미분, 선택적 TF 비교 | 01, 02, 03, 08 |
| 5 | `05_matplotlib_korean_font.py` | OS별 한글 폰트 자동 설정 및 저장 테스트 | 12, 13 (버그 수정) |
| 6 | `06_challenge_cpu_vs_gpu_benchmark.py` | 행렬 크기별 CPU vs GPU 벤치마크 | 14 (도전 01) |
| 7 | `07_challenge_conditional_autograd.py` | 조건부 분기(`if`, `torch.where`)와 자동 미분 검증 | 15 (도전 02) |

그래프 창을 띄우지 않고 PNG만 저장하려면 `--no-show` 옵션을 붙이세요.

```powershell
uv run --no-sync python torch_lab/pytorch_step_by_step/01_intro/06_challenge_cpu_vs_gpu_benchmark.py --no-show
```

## 핵심 개념 정리

### 1. 동적 계산 그래프 (Define-by-Run)
PyTorch는 코드가 **실행되는 순간** 계산 그래프를 만듭니다. 따라서 Python의 `if`문이나 `for`문 같은 제어 흐름을 그대로 써도 `backward()`가 정확하게 기울기를 계산합니다.

### 2. GPU 시간 측정 시 주의할 점
CUDA 연산은 **비동기(asynchronous)**입니다. 따라서 타이머 시작 전과 종료 전에 반드시 `torch.cuda.synchronize()`를 호출하고, 첫 실행(워밍업)을 제외해야 정확한 시간을 얻을 수 있습니다.

## 원본 대비 주요 수정 사항
- `06_import_torch.py`: `print('PyTorch Version:{torch.__version__}')`의 `f` 접두사 누락 수정.
- `01`, `08`: `tensorflow` 미설치 시에도 중단되지 않도록 선택적 import 처리.
- `13_plt_figure.py`: `import matplotlib.pyplot as plt` 누락 수정 및 OS별 폰트 자동 탐색.
- `07_challenge_conditional_autograd.py`: `mean()` 대신 `sum()`을 사용해 도함수 값 `dy_i/dx_i`가 이론값과 직접 일치하도록 개선.

## 스스로 해보기 (연습 문제)
1. `01_hello_pytorch.py`에서 `torch.tensor([1, 2, 3])`의 `dtype`과 `torch.tensor([1.0, 2.0, 3.0])`의 `dtype` 차이를 확인하세요.
2. `06_challenge_cpu_vs_gpu_benchmark.py --sizes 100 500 1000 2000 --no-show`를 실행해 행렬이 커질수록 GPU 가속 배율이 어떻게 변하는지 기록하세요.
3. `07_challenge_conditional_autograd.py`에서 `x > 0`일 때 `x**3`으로 바꾸고, 이론적 도함수 `3 * x**2`와 일치하는지 확인하세요.

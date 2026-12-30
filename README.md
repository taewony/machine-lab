# machine-lab

> Windows PC에서 Git, uv, Python을 처음 설치하고, RTX 5070 GPU로 PyTorch를 실행하는 안내입니다.

> **python-master** 및 **modern-ai** 폴더에서 머신러닝 및 딥러닝 실습을 진행하기 위한 환경 세팅 작업입니다.

> 모든 명령은 **PowerShell terminal**에서 실행합니다. (시작 메뉴 → `PowerShell` 검색)

> GTX 1060을 쓴다면 [부록](#부록-gtx-1060-pc에서-실행하기)도 함께 보세요.

## 1. NVIDIA 드라이버와 CUDA 버전 확인

```powershell
nvidia-smi
```

출력 상단에서 `Driver Version`과 `CUDA Version`, 표에서 GPU 이름을 확인합니다.

| 항목 | RTX 5070 PC에 필요한 값 |
|---|---|
| GPU 이름 | NVIDIA GeForce RTX 5070 |
| CUDA Version | 13.2 이상 |

- `CUDA Version`은 **드라이버가 지원하는 최대 버전**입니다. 설치된 CUDA Toolkit 버전이 아닙니다.
- 값이 13.2보다 낮거나 명령이 실행되지 않으면 https://www.nvidia.com/drivers 에서 최신 드라이버를 설치하고 재부팅합니다.
- CUDA Toolkit은 따로 설치하지 않아도 됩니다. 필요한 라이브러리는 PyTorch 패키지에 들어 있습니다.

## 2. Git과 uv 설치

```powershell
winget install --id Git.Git -e
winget install --id astral-sh.uv -e
winget install --id Microsoft.VCRedist.2015+.x64 -e
```

설치가 끝나면 **PowerShell을 닫고 새로 연 뒤** 확인합니다.

```powershell
git --version
uv --version
```

`winget`을 쓸 수 없다면 Git은 https://git-scm.com/download/win 에서 내려받고, uv는 다음 명령으로 설치합니다.

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

## 3. Python 설치

Python은 uv로 설치합니다. 이 프로젝트는 3.12를 사용합니다.

```powershell
uv python install 3.12
uv python list
```

## 4. 저장소 내려받기

원하는 작업 폴더에서 실행합니다. 예시는 `D:\builds`입니다. D 드라이브가 없으면 `C:\builds`를 쓰세요.

```powershell
mkdir D:\builds -Force
cd D:\builds
git clone https://github.com/taewony/machine-lab.git
cd machine-lab
```
이후에는
```
git pull
uv sync
```
> uv sync는 pyproject.toml과 uv.lock에 정의된 프로젝트 의존성 명세를 실제 가상환경(.venv)에 동기화하는 명령

## 5. pyproject.toml 확인 (RTX 5070)

```powershell
notepad pyproject.toml
```

파일 아래쪽의 `[[tool.uv.index]]`부터 끝까지를 다음 내용으로 바꾸고 저장합니다. 이미 같다면 넘어갑니다.

```toml
[[tool.uv.index]]
name = "pytorch-cu132"
url = "https://download.pytorch.org/whl/cu132"
explicit = true

[tool.uv.sources]
torch = { index = "pytorch-cu132" }
torchvision = { index = "pytorch-cu132" }
torchaudio = { index = "pytorch-cu132" }
```

`name`과 `index`의 값은 반드시 같아야 합니다. 다르면 `references an undeclared index` 오류가 납니다.
RTX 5070에는 cu126을 사용할 수 없습니다.

## 6. 설치하고 실행하기

```powershell
uv sync
uv run python check_gpu.py
```

처음에는 수 GB를 내려받으므로 시간이 걸립니다. `uv sync`는 `.venv` 가상환경을 만들고 `uv.lock`을 갱신합니다. 가상환경을 직접 활성화할 필요는 없습니다.

정상이라면 다음 항목이 보입니다. (일부만 표시)

```text
PyTorch 버전     : 2.16.0+cu132
CUDA 사용 가능   : True
빌드 CUDA 버전   : 13.2
[GPU 0] NVIDIA GeForce RTX 5070
  - Compute Cap  : 12.0
GPU 텐서 연산 테스트 성공: tensor([2., 4., 6.], device='cuda:0')
```

마지막 줄의 **연산 테스트 성공**까지 확인해야 합니다.

참고로 저장소의 변경 내용을 다시 내려받으려면 아래 실행.
```
git pull
```

## 7. 문제 해결

| 증상 | 확인할 것 |
|---|---|
| `git` 또는 `uv`를 찾을 수 없음 | PowerShell을 새로 열기 |
| `references an undeclared index` | 5단계의 index 이름 일치 여부 |
| `PyTorch 버전`이 `+cpu`이거나 `+cu...`가 없음 | 5단계 수정 후 `uv sync --reinstall-package torch` |
| `CUDA 사용 가능 : False` | `nvidia-smi`와 드라이버 버전 |
| `no kernel image is available` | GPU와 CUDA 빌드 조합 (RTX 5070은 cu132) |
| DLL 로드 오류 | Visual C++ 재배포 패키지 설치 후 재부팅 |

해결되지 않으면 오류 메시지 전체와 `nvidia-smi` 결과를 함께 공유하세요.

---

## 부록: GTX 1060 PC에서 실행하기

GTX 1060은 Pascal 세대라서 cu132를 쓸 수 없습니다. **cu126과 PyTorch 2.14.1**을 사용합니다.
`nvidia-smi`의 `CUDA Version`은 12.6 이상이면 됩니다.

1~4단계를 마친 뒤, 5단계 대신 `pyproject.toml`을 다음과 같이 수정합니다.

**(1) `dependencies`의 torch 관련 세 줄**

```toml
    "torch==2.14.1",
    "torchaudio>=2.11.0,<2.12",
    "torchvision==0.29.1",
```

**(2) `[[tool.uv.index]]`부터 파일 끝까지**

```toml
[[tool.uv.index]]
name = "pytorch-cu126"
url = "https://download.pytorch.org/whl/cu126"
explicit = true

[tool.uv.sources]
torch = { index = "pytorch-cu126" }
torchvision = { index = "pytorch-cu126" }
torchaudio = { index = "pytorch-cu126" }
```

**(3) 실행**

```powershell
uv sync
uv run python check_gpu.py
```

`PyTorch 버전`이 `2.14.1+cu126`, `Compute Cap`이 `6.1`이고 연산 테스트가 성공하면 됩니다.

**주의할 점**

- GTX 1060 3GB 모델은 GPU 메모리가 작습니다. `CUDA out of memory`가 나면 batch size를 줄이거나 작은 모델을 사용하세요.
- 이 수정으로 바뀐 `pyproject.toml`과 `uv.lock`은 RTX 5070용 설정을 덮어쓰지 않도록 **commit하거나 push하지 마세요.**
- 저장소에서 받은 상태로 되돌리려면 `git restore pyproject.toml uv.lock`을 실행합니다.
- 로컬의 모든 변경 사항을 무시하고 원격 저장소(remote repo)의 최신 상태로 강제 동기화하려면 git fetch --all과 git reset --hard origin/main 명령어를 순서대로 실행하시면 됩니다.
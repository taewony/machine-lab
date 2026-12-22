# 데이터 분석 · ML · DL 실무형 커리큘럼 설계 (Control Plane / Data Plane)

Control Plane과 Data Plane의 분리를 하드웨어 메모리 레이아웃에 직접 매핑하면, 소프트웨어의 추상화 계층이 사라지고 CPU 캐시 라인(Cache Line)과 GPU 워프(Warp) 실행 모델에 1:1로 동기화되는 초고성능 메모리 구조가 만들어집니다.
전통적인 객체지향(OOP) 방식이 Control과 Data를 한 객체에 섞어 메모리를 파편화시키는 반면, 두 평면을 분리하면 하드웨어가 가장 좋아하는 선형적(Linear)이고 예측 가능한 메모리 접근을 강제할 수 있습니다.

## 1. 메모리 레이아웃의 근본적 변화: AoS에서 SoA로

프로그래머가 struct나 class를 평면별로 분리할 때 발생하는 가장 극적인 변화는 메모리 배치 구조입니다.

- 혼합형 구조 (AoS: Array of Structures) - 하드웨어 비친화적

	- [상태(Control) | 위치(Data) | 속도(Data) | 콜백포인터(Control)]가 하나의 객체로 묶여 메모리에 배열됩니다.
  
	- 위치만 업데이트하고 싶어도 불필요한 상태 변수와 포인터가 CPU 캐시 라인(보통 64 Bytes)을 함께 차지하여 캐시 낭비(Cache Pollution)가 발생합니다.
  
- 평면 분리형 구조 (SoA: Structure of Arrays) - 하드웨어 최적화

	- Data Plane 메모리: [위치1, 위치2, 위치3...]과 [속도1, 속도2, 속도3...]이 오직 순수 데이터만으로 연속된 메모리 블록(Contiguous Memory)을 이룹니다.
  
	- Control Plane 메모리: [상태1, 상태2, 상태3...] 및 분기/라우팅 테이블은 별도의 제어용 메모리 영역에 격리됩니다.

## 2. CPU 아키텍처 매핑: 캐시, 프리페처, SIMD

Control/Data Plane으로 나뉜 메모리 레이아웃은 현대 CPU의 3가지 핵심 가속 장치를 100% 활용합니다.

CPU 하드웨어 유닛	/ 매핑되는 평면	/ 메모리 레이아웃이 주는 이점
- L1/L2 데이터 캐시 & 프리페처 (Prefetcher)	/ Data Plane
	- 데이터가 패딩(Padding)이나 포인터 없이 촘촘히 붙어 있어, 한 번의 캐시 라인 로드로 수십 개의 데이터를 동시에 읽어옵니다. 하드웨어 프리페처가 다음 메모리 주소를 완벽히 예측합니다.
- SIMD 유닛 (AVX-512, NEON)	/ Data Plane
	- 데이터 평면의 배열은 제어 분기(if)가 없으므로, 단일 명령어로 8~16개의 데이터를 한 번에 연산하는 벡터화(Vectorization)가 컴파일러 수준에서 자동 적용됩니다.
- 분기 예측기 (Branch Predictor) & 명령어 캐시	/ Control Plane
	- 제어 로직과 상태 머신만 따로 모여 있어 조건 분기 패턴이 단순해지고, 분기 예측 실패(Branch Misprediction)로 인한 파이프라인 초기화가 급감합니다.

## 3. GPU 아키텍처 매핑: 워프(Warp)와 메모리 병합(Coalescing)

> GPU는 태생적으로 거대한 Data Plane 전용 프로세서이며, CPU가 Control Plane 역할을 수행하는 이기종(Heterogeneous) 아키텍처입니다. 소프트웨어를 두 평면으로 나누면 CPU-GPU 간 장벽이 사라집니다.

1. Zero-Copy PCIe / 통합 메모리 전송:
	- Data Plane 구조체는 포인터(메모리 주소 참조)나 가상 함수 테이블(vtable)을 전혀 포함하지 않는 POD(Plain Old Data) 형태가 됩니다.
	- 따라서 직렬화(Serialization) 과정 없이 RAM에 있는 Data Plane 블록을 통째로 DMA(Direct Memory Access)를 통해 GPU VRAM으로 즉시 복사할 수 있습니다.
2. 워프 분기(Warp Divergence) 제거:
	- GPU는 32개(NVIDIA 기준)의 스레드가 한 묶음(Warp)으로 동일한 명령어를 동시에 실행(SIMT)합니다.
	- Data Plane 메모리에는 조건 분기용 상태 값이 섞여 있지 않으므로, 32개 스레드가 서로 다른 경로로 빠지는 성능 저하(Warp Divergence) 없이 최고 속도로 연산합니다.
3. 글로벌 메모리 병합 접근 (Coalesced Memory Access):
	- 인접한 GPU 스레드들이 인접한 Data Plane 배열 인덱스에 동시에 접근하므로, GPU 메모리 컨트롤러가 수십 번의 메모리 요청을 단 한 번의 트랜잭션으로 합쳐 처리합니다.

## 4. 실전 메모리 아키텍처 청사진 (Vertical Full-Stack)

> 이 이론을 실제 시스템 메모리에 구현할 때는 다음과 같이 3개의 물리적/논리적 영역으로 나뉩니다.
```SVG
[ Control Plane Memory ] (CPU L1/L2 상주, 빈번한 읽기/쓰기, 분기 중심)
 ├── State_Flags[]      : 활성/비활성, 에러 상태 비트마스크
 ├── Routing_Table[]    : 어떤 Data 블록을 어떤 파이프라인에 넣을지 결정하는 인덱스
 └── Allocator_Meta     : 메모리 풀 관리 정보

       │  (제어 신호: 오직 '인덱스'와 '길이'만 전달)
       ▼

[ Data Plane Memory ]    (대용량 연속 배열, SIMD/GPU 직접 매핑, 순수 값)
 ├── Position_Buffer[]  : [x1, y1, z1, x2, y2, z2, ...] (64-byte 정렬)
 ├── Velocity_Buffer[]  : [vx1, vy1, vz1, vx2, vy2, vz2, ...]
 └── Result_Buffer[]    : 연산 결과가 기록될 출력 전용 버퍼 (Write-Combining)

```

- 경계의 규칙 (The Bridge): Control Plane은 Data Plane 내부의 값을 직접 읽고 쓰며 판단하지 않습니다. 대신 Control Plane이 상태 전이를 결정한 뒤, "Data Plane의 0번부터 1024번 인덱스까지 연산 커널을 실행하라"는 명령(Command Buffer)만 내립니다.

## 요약, 추가 학습 주제

> 이 접근법은 소프트웨어 설계 단계에서부터 '제어 흐름을 위한 메타데이터'와 '순수 연산을 위한 페이로드'의 메모리 주소를 물리적으로 분리함으로써, 현대의 게임 엔진(ECS 아키텍처), 고빈도 매매(HFT) 시스템, AI 추론 엔진이 극한의 성능을 내기 위해 사용하는 하드웨어-소프트웨어 공동 설계(Hardware-Software Co-design)의 정수를 그대로 이론화한 것입니다.

- 가상의 언어/컴파일러 설계: 프로그래머가 평면을 지정하면 컴파일러가 자동으로 AoS를 SoA로 변환하고 메모리 정렬(Alignment)을 강제하는 문법 설계
- 경계면(Bridge) 처리 기법: 데이터 값에 따라 분기가 꼭 필요한 경우(예: 체력이 0 이하가 되면 사망 처리), Data Plane의 순수성을 깨지 않고 Control Plane으로 신호를 넘기는 패턴

---

# NumPy, PyTorch, Pandas

> NumPy, PyTorch, Pandas를 단순 API 사용법이 아닌 'Python(Control Plane)이 C++/CUDA 기반의 연속된 메모리 버퍼(Data Plane)를 조율하는 시스템'으로 바라보고 학습하면, 데이터 분석가를 넘어 고성능 시스템 프로그래머 수준으로 도약할 수 있습니다.

> 파이썬 생태계의 이 세 라이브러리는 태생부터 Python 인터프리터가 Control Plane 역할을 하고, 하단의 C/C++/CUDA 엔진이 Data Plane 역할을 수행하는 완벽한 수직 분리 아키텍처입니다.
각 라이브러리를 시스템 프로그래밍 관점에서 해부하며 학습하는 로드맵을 제시합니다.

## 1. 라이브러리별 Control / Data Plane 매핑

먼저 세 라이브러리가 내부적으로 두 평면을 어떻게 나누고 있는지 구조를 파악해야 합니다.

라이브러리 / Control Plane (Python 계층) / Data Plane (하부 엔진 및 메모리)/ 핵심 학습 키워드 (시스템 관점)
- NumPy	ndarray 메타데이터 객체 (shape, strides, dtype 관리)
	- C로 할당된 단일 연속 힙(Heap) 메모리 블록 (data 포인터)
	- Strides(보폭), Memory Alignment, Vectorization(SIMD), Zero-Copy View

- PyTorch	Python Dispatcher, Autograd 엔진, CUDA Stream 스케줄러
	- CPU RAM 또는 GPU VRAM에 할당된 Storage (비동기 커널 실행)
	- Storage vs Tensor, Asynchronous Execution, CUDA Streams, Kernel Fusion
  
- Pandas	Index 객체, 결측치(NaN) 처리 로직, 메타데이터 조율
	- NumPy 배열 블록(BlockManager) 또는 Apache Arrow 컬럼 버퍼
	- Columnar Memory(SoA), Copy-on-Write(CoW), Arrow Zero-Copy


## 2. 단계별 시스템 프로그래밍 학습 가이드


### 1단계: NumPy — 메모리 레이아웃과 Strides 장악하기

NumPy를 배울 때 수학 함수(np.mean, np.dot) 대신 메모리 포인터와 주소 계산 방식을 먼저 파고들어야 합니다.

- 메타데이터(Control)와 버퍼(Data) 분리 확인: arr.__array_interface__를 출력해 실제 데이터가 저장된 메모리 주소(data 포인터)와 메타데이터를 직접 확인하세요.
- View vs Copy의 시스템적 이해: 슬라이싱(arr[::2])이나 전치(arr.T)를 할 때 Data Plane 메모리는 1바이트도 복사되지 않고, 오직 Control Plane의 strides(다음 원소로 가기 위해 건너뛸 바이트 수) 값만 바뀝니다.
- 학습 실습: 의도적으로 비연속 메모리(non-contiguous) 배열을 만든 뒤, np.ascontiguousarray()로 메모리 정렬을 맞추었을 때 CPU 캐시 적중률 변화에 따른 연산 속도 차이를 벤치마킹해 보세요.

### 2단계: Pandas — SoA(Structure of Arrays)와 Arrow 메모리 모델 이해하기

Pandas는 전형적인 컬럼 기반(SoA) Data Plane 시스템입니다. 이를 행(Row) 단위로 다루는 순간 Control Plane 오버헤드가 폭발합니다.

- Control Plane 병목 체감하기: df.iterrows()나 apply()를 사용하면 C/Arrow의 Data Plane에서 데이터를 매번 꺼내 Python 객체(Control Plane)로 박싱(Boxing)하므로 속도가 수백 배 느려집니다. 이를 시스템 관점에서 프로파일링해 보세요.
- Apache Arrow 백엔드 분석: 최신 Pandas(2.0 이상)는 내부 Data Plane을 기존 NumPy BlockManager에서 Apache Arrow 메모리 포맷으로 전환하고 있습니다. Arrow가 어떻게 문자열과 결측치(Bitmask)를 연속된 메모리에 배치해 Zero-Copy를 달성하는지 학습하세요.

## 3단계: PyTorch — 이기종(CPU-GPU) 비동기 제어와 커널 퓨전

PyTorch는 CPU(Control Plane)가 GPU(Data Plane)에 비동기 명령(Command)을 내리는 구조의 정점입니다.
- 비동기 실행(Asynchronous Execution) 추적: 파이썬 코드가 c = a + b를 통과했다고 해서 GPU 연산이 끝난 것이 아닙니다. CPU는 CUDA 큐(Stream)에 작업 지시서만 넣고 다음 줄로 넘어갑니다. torch.cuda.synchronize()를 통해 두 평면이 동기화되는 지점을 명확히 측정하는 법을 익히세요.
- Tensor와 Storage 분리: tensor.storage()(또는 untyped_storage())를 통해 여러 텐서가 하나의 물리적 GPU 메모리를 어떻게 공유하는지 확인하세요.
- 메모리 대역폭 병목과 torch.compile: 연산(ALU)보다 메모리 읽기/쓰기(Memory Bandwidth)가 느린 현대 하드웨어의 특성을 이해해야 합니다. torch.compile()이 파이썬의 제어 흐름(Control Plane)을 추적(Tracing)하여 여러 개의 작은 GPU 커널을 하나로 합치는 Kernel Fusion(커널 융합) 원리를 학습하세요.

## 3. 추천 학습 액션 플랜 (시스템 레벨 도약)

단순히 코드를 짜는 것을 넘어 아래 3가지 도구를 습관적으로 함께 사용하세요.
1. 프로파일러로 두 평면의 경계 시각화: PyTorch Profiler나 Python의 cProfile을 실행해 타임라인을 보세요. CPU가 GPU에 명령을 내리는 시간(Control Overhead)이 실제 GPU 커널이 도는 시간(Data Execution)보다 길다면 아키텍처 설계가 잘못된 것입니다.
2. C/C++ 확장 직접 연결해 보기: NumPy의 ctypes나 PyTorch의 C++ Extension을 사용해, 파이썬에서 할당한 Data Plane의 메모리 포인터(data_ptr())를 C++ 함수로 직접 넘겨 포인터 연산으로 값을 수정해 보세요. 추상화가 완전히 걷히는 경험을 할 수 있습니다.
3. 메모리 복사(Data Movement) 감시하기: 시스템 프로그래밍에서 가장 비싼 비용은 연산이 아니라 메모리 복사(RAM ↔ VRAM, 또는 힙 재할당)입니다. 모든 코드를 작성할 때마다 *"지금 이 줄에서 Data Plane의 메모리가 새로 할당되는가, 아니면 Control Plane의 메타데이터만 바뀌는가?"*를 자문하며 학습하세요.


- 실습 코드 예제: NumPy/PyTorch에서 strides와 data_ptr()를 조작해 Zero-Copy와 메모리 정렬 성능을 직접 측정하는 벤치마크 코드심화 아키텍처 분석: torch.compile이나 Triton을 사용해 파이썬 Control Plane 오버헤드를 완전히 제거하고 커스텀 GPU 커널을 작성하는 원리
원하시는 방향을 알려주시면 이어서 안내해 드리겠습니다.

---

# 데이터 분석 · ML · DL 실무형 커리큘럼 설계 (Control Plane / Data Plane)

## 1. 설계 철학

ML 시스템을 데이터가 흐르는 길과 그 흐름을 통제하는 층으로 나누어 가르칩니다. 수업에서는 두 plane을 이렇게 정의하면 좋습니다.

| | Data Plane | Control Plane |
|---|---|---|
| 정의 | 데이터와 텐서가 실제로 **흐르고 계산되는 경로** | 그 흐름을 **설정, 실행, 관찰, 통제**하는 층 |
| 대표 요소 | ndarray/DataFrame 연산, 전처리, Dataset/DataLoader, forward/backward, 추론 | config, seed, 실험 추적, 체크포인트, 로깅, 검증/테스트, 스케줄링, 배포, 모니터링 |
| 질문 | "데이터가 어떻게 변환되고 계산되는가?" | "이걸 어떻게 재현·비교·운영하는가?" |
| 실패 양상 | 느림, shape 오류, 메모리 문제, 데이터 누수 | 재현 불가, 어떤 실험이 좋았는지 모름, 배포 불가 |

**핵심 원칙**
- 매주 두 plane을 모두 다룹니다. 이 구조가 전체 과정에서 일관됩니다.
- 처음에는 노트북에서 시작하고, 4주차부터 스크립트·모듈 구조로 옮깁니다.
- "직접 구현 → 라이브러리 사용" 순서로 진행해 원리를 이해시킵니다.
- 학생 코드는 매주 Git에 올리고 PR 리뷰를 받습니다. 현업의 협업 방식을 그대로 체험하게 하기 위해서입니다.

**가정**: 16주, 주 1회 3시간, Python 기초 문법을 아는 학생을 기준으로 했습니다. 다르면 조정하겠습니다.

---

## 2. 전체 로드맵 (16주)

### Phase 1. 데이터 기초 (1~4주): numpy, pandas

| 주 | Data Plane | Control Plane | 실습 |
|---|---|---|---|
| 1 | ndarray, dtype, shape, broadcasting, 벡터화 (for문 vs 벡터화 속도 비교) | venv, requirements 고정, Git 기초, seed 고정, 프로젝트 폴더 구조 | 반복문 코드를 벡터화로 바꾸고 속도 측정 |
| 2 | pandas 핵심: 인덱싱, groupby, merge, 결측치, 시계열 | 데이터 검증(assert, 스키마 체크), logging 모듈 | 지저분한 실제 CSV 정제 |
| 3 | EDA, 시각화, 이상치, **데이터 누수** 개념 | 노트북 → `.py` 모듈화, argparse CLI | EDA 노트북을 `preprocess.py`로 변환 |
| 4 | 미니 프로젝트 1 | pytest로 전처리 함수 테스트, 재실행 가능한 파이프라인 | raw → processed(parquet) 파이프라인 |

### Phase 2. 고전 ML (5~8주): numpy 직접 구현 + scikit-learn

| 주 | Data Plane | Control Plane | 실습 |
|---|---|---|---|
| 5 | 선형/로지스틱 회귀를 **numpy로 직접 구현** (손실, 경사하강법) | YAML config로 하이퍼파라미터 분리 | numpy 회귀 vs sklearn 결과 비교 |
| 6 | 평가 지표, train/val/test 분할, 교차검증, 과적합 | 실험 기록 (CSV → MLflow 또는 W&B), 재현성 검증 | 같은 seed로 두 번 돌려 결과 일치 확인 |
| 7 | 트리/앙상블, 피처 엔지니어링, sklearn Pipeline | 파이프라인·모델 직렬화(joblib), 모델 버전 이름 규칙 | 피처 실험 5개 이상 비교표 작성 |
| 8 | 미니 프로젝트 2 + 중간 점검 | 실험 비교 리포트 (어떤 변경이 성능에 기여했나) | 팀별 코드 리뷰 |

### Phase 3. 딥러닝 (9~13주): torch

| 주 | Data Plane | Control Plane | 실습 |
|---|---|---|---|
| 9 | Tensor, autograd, numpy와의 대응, device(CPU/GPU), 메모리 | 학습 루프를 **직접** 작성하는 연습 | numpy 회귀를 torch로 옮기고 autograd 검증 |
| 10 | `nn.Module`, loss, optimizer, MLP | train/eval 모드, 로깅, early stopping | MLP로 정형 데이터 학습 |
| 11 | **Dataset/DataLoader**, transform, collate_fn, num_workers, 병목 프로파일링 | 체크포인트 저장/재개, 학습 중단 후 복구 | 커스텀 Dataset 구현, 로딩 속도 최적화 |
| 12 | CNN, 전이학습 (이미지) | config 기반 실험, 간단한 sweep | 사전학습 모델 fine-tuning |
| 13 | 시퀀스/Transformer 기초 (텍스트 또는 시계열) | AMP(mixed precision), gradient clipping, LR scheduler | 학습 안정화 기법 ablation |

### Phase 4. 엔지니어링 (14~16주): 운영으로 확장

| 주 | Data Plane | Control Plane | 실습 |
|---|---|---|---|
| 14 | 추론 경로: `torch.save`/state_dict, 배치 추론, ONNX 소개 | FastAPI 추론 API, 모델 레지스트리 개념, 입력 검증 | 학습 모델을 API로 서빙 |
| 15 | 학습/서빙 간 전처리 일치(skew) 문제 | Docker, GitHub Actions CI, 데이터 드리프트·성능 모니터링 개념 | 컨테이너화 + 테스트 자동화 |
| 16 | 캡스톤 발표 | 코드 리뷰, 회고 | 최종 발표 및 리뷰 |

---

## 3. 한 회차(3시간) 운영 틀

| 시간 | 내용 |
|---|---|
| 0:00~0:20 | 지난 과제 리뷰, 공통 실수 공유 |
| 0:20~1:10 | **Data Plane 강의 + 라이브 코딩** |
| 1:10~1:20 | 휴식 |
| 1:20~2:10 | **Control Plane 강의 + 라이브 코딩** (같은 코드를 통제 가능하게 만드는 과정) |
| 2:10~2:50 | 실습 (페어 프로그래밍) |
| 2:50~3:00 | 정리와 과제 안내 |

핵심은 같은 코드를 두 번 보는 것입니다. 먼저 돌아가게 만들고(data), 그다음 재현·비교·운영 가능하게 만듭니다(control).

---

## 4. 캡스톤 프로젝트 (12주차부터 병행)

팀(2~3명)이 주제를 하나 골라 다음을 모두 갖춘 결과물을 만듭니다.

- **Data plane 요건**: 원시 데이터 → 전처리 → Dataset/DataLoader → 학습 → 평가
- **Control plane 요건**: config 파일, 고정 seed, 실험 기록, 체크포인트, 테스트, README, 추론 API
- **제출물**: Git 저장소 + 5분 데모 + 실험 비교 리포트

**권장 저장소 구조** (1주차에 템플릿으로 제공)
```
project/
├── configs/          # control: YAML 설정
├── data/             # raw / processed
├── src/
│   ├── data/         # data plane: 전처리, Dataset
│   ├── models/       # data plane: 모델 정의
│   ├── train.py      # control: 학습 오케스트레이션
│   └── evaluate.py
├── tests/            # control: 검증
├── scripts/
├── requirements.txt
└── README.md
```

---

## 5. 평가 방식

| 항목 | 비중 | 기준 |
|---|---|---|
| 주간 과제 (Git 제출) | 30% | 정확성 + 코드 구조 |
| 미니 프로젝트 2회 | 25% | 재현 가능성, 테스트 유무 |
| 캡스톤 | 35% | 두 plane 요건 충족도, 발표 |
| 참여·코드 리뷰 | 10% | 리뷰 코멘트의 질 |

**공통 루브릭 질문 4가지**: 다른 사람이 clone해서 그대로 재현할 수 있는가? 결과가 왜 달라졌는지 설명할 수 있는가? 데이터 누수는 없는가? 설정을 바꿔 다시 돌릴 수 있는가?

---

## 6. 운영 조언

1. **처음부터 프레임워크를 쓰지 않습니다.** 5주차 numpy 구현과 9주차 학습 루프 직접 작성이 이후 모든 디버깅 능력의 기반이 됩니다.
2. **실패 사례를 의도적으로 보여줍니다.** 누수로 인한 가짜 고성능, seed 미고정으로 인한 재현 실패, DataLoader 병목을 직접 겪게 하면 control plane의 필요성이 체감됩니다.
3. **도구는 최소화합니다.** Git, YAML, pytest, MLflow(또는 W&B), FastAPI, Docker 정도로 충분합니다. 도구 수업이 되지 않게 주의하세요.
4. **GPU가 없어도 진행 가능하게 설계합니다.** 12주차 이전에는 작은 데이터로 CPU에서 돌리고, 이후에는 Colab 등을 활용하세요.
5. **상급 학생용 심화 과제**를 매주 하나씩 준비해 두면 수준 차이를 흡수할 수 있습니다. 예를 들어 DataLoader 커스텀 샘플러, 분산 학습 개념 정리 등이 있습니다.

---

# 파이썬 자료구조 → numpy / torch 처리 가이드

## 1. 핵심 멘탈 모델

학생들에게 가장 먼저 심어줄 한 문장은 이것입니다.

> **list/dict는 "객체를 가리키는 포인터 모음"이고, ndarray/Tensor는 "같은 타입이 연속으로 놓인 메모리 덩어리"다.**

| | Python list | numpy ndarray | torch Tensor |
|---|---|---|---|
| 원소 타입 | 제각각 허용 | 전부 동일 dtype | 전부 동일 dtype |
| 메모리 | 객체 포인터 배열 (객체는 흩어짐) | 연속 메모리 | 연속 메모리 (CPU/GPU) |
| 연산 | 인터프리터가 원소마다 처리 | C 루프로 일괄 처리 | C++/CUDA 일괄 처리 |
| 차원 | 중첩으로 흉내 (ragged 가능) | 정형 N차원 (rectangular) | 정형 N차원 |
| 추가 기능 | - | 브로드캐스팅 | autograd, device |

그래서 **변환은 곧 "타입 통일 + 메모리 재배치(복사)"** 입니다. 이 관점으로 아래 규칙이 모두 설명됩니다.

```python
import sys, numpy as np
lst = list(range(1_000_000))
arr = np.arange(1_000_000)
print(sys.getsizeof(lst) + sum(sys.getsizeof(x) for x in lst))  # 약 36MB
print(arr.nbytes)                                               # 8MB
```

---

## 2. list → numpy

```python
np.array([1, 2, 3])            # int64
np.array([1.0, 2, 3])          # float64 (하나라도 float이면 승격)
np.array([1, "a", 3.5])        # '<U32' 문자열로 승격 (조용히 일어남)
np.array([[1, 2], [3, 4]])     # (2, 2)
```

**규칙과 함정**

| 상황 | 동작 | 교육 포인트 |
|---|---|---|
| 혼합 타입 | 공통 상위 타입으로 **조용히 승격** | 숫자가 문자열이 되는 버그의 원인 |
| 길이가 다른 중첩 list (ragged) | numpy 1.24+ 에서 `ValueError`. `dtype=object`로 우회 가능하나 **느리고 연산 불가** | 패딩 또는 마스크가 필요한 이유 |
| `None` 포함 | `object` dtype 또는 `float`의 NaN으로 직접 처리 필요 | 결측치 처리는 pandas에서 |
| `np.array(lst)` | **항상 복사** | 큰 데이터는 한 번만 변환 |
| `np.asarray(x)` | x가 이미 ndarray면 **복사 안 함** | 함수 입력 정규화에 사용 |

```python
np.array([[1, 2], [3]])                    # ValueError (ragged)
np.array([[1, 2], [3]], dtype=object)      # 되지만 object 배열 → 벡터화 이점 없음
```

**역변환**: `arr.tolist()` (파이썬 기본 타입으로 돌아옴). `list(arr)`는 `np.int64` 객체 리스트가 되므로 JSON 저장 시 오류가 납니다. 이 차이는 꼭 보여주세요.

```python
import json
json.dumps(list(np.array([1, 2])))      # TypeError: int64 is not JSON serializable
json.dumps(np.array([1, 2]).tolist())   # OK
```

---

## 3. list → torch

```python
torch.tensor([1, 2, 3])        # int64
torch.tensor([1.0, 2.0])       # float32  ← numpy(float64)와 다름!
torch.tensor([[1, 2], [3, 4]]) # (2, 2)
```

**numpy와의 기본 dtype 차이는 가장 흔한 버그 원인**입니다.

| 입력 | numpy 기본 | torch 기본 |
|---|---|---|
| `[1.0, 2.0]` | float64 | **float32** |
| `[1, 2]` | int64 (Windows + numpy<2는 int32) | int64 |
| `[True, False]` | bool | bool |

```python
x = torch.from_numpy(np.array([1.0, 2.0]))   # float64
w = torch.nn.Linear(2, 1)                    # float32 가중치
w(x)  # RuntimeError: mat1 and mat2 must have the same dtype
```
해결: 데이터 단계에서 `astype(np.float32)` 로 통일합니다. 이것은 data plane 규칙으로 정해두는 것이 좋습니다.

**tensor의 list를 합칠 때**

```python
ts = [torch.randn(3) for _ in range(4)]

torch.stack(ts)   # (4, 3)  새 차원 생성
torch.cat(ts)     # (12,)   기존 차원으로 이어붙임
torch.tensor(ts)  # 권장하지 않음 (경고/느림, 여러 원소 텐서에서는 오류)
```

**ragged 시퀀스 (NLP, 가변 길이 시계열)**: 길이가 다르면 `stack` 불가 → 패딩이 필요합니다.

```python
from torch.nn.utils.rnn import pad_sequence
seqs = [torch.tensor([1, 2, 3]), torch.tensor([4, 5])]
pad_sequence(seqs, batch_first=True, padding_value=0)   # (2, 3)
```

---

## 4. numpy ↔ torch: 복사 vs 공유

| 방법 | 메모리 | 비고 |
|---|---|---|
| `torch.tensor(arr)` | **복사** | 안전한 기본값 |
| `torch.from_numpy(arr)` | **공유** | 한쪽 수정 시 다른 쪽도 변경 |
| `torch.as_tensor(arr)` | 가능하면 공유 | dtype/device 맞으면 복사 안 함 |
| `t.numpy()` | **공유** (CPU 텐서만) | |
| `t.detach().cpu().numpy()` | 상황에 따라 | 학습 중 텐서의 표준 변환 |

```python
a = np.zeros(3)
t = torch.from_numpy(a)
a[0] = 99
print(t)   # tensor([99., 0., 0.], dtype=torch.float64)  ← 같이 바뀜
```

`t.numpy()`가 실패하는 두 경우는 학생들이 자주 만납니다.
- `requires_grad=True` → `.detach()` 필요
- GPU에 있음 → `.cpu()` 필요

---

## 5. dict 처리

**dict는 직접 배열로 변환되지 않습니다.** 용도별로 패턴이 다릅니다.

```python
np.array({"a": 1})   # array({'a': 1}, dtype=object)  ← 0차원 object 배열. 의미 없음
```

### 5-1. dict of lists (컬럼형 데이터) → pandas 경유

```python
data = {"age": [20, 30, 40], "income": [3.1, 4.5, 5.2]}
df = pd.DataFrame(data)
X = df.to_numpy(dtype=np.float32)     # (3, 2)
X_t = torch.from_numpy(X)
```

### 5-2. list of dicts (레코드형, JSON/API 응답) → pandas

```python
records = [{"age": 20, "income": 3.1}, {"age": 30, "income": 4.5}]
df = pd.DataFrame(records)
```

### 5-3. dict로 **매핑 테이블** 만들기 (범주형 인코딩, vocab)

```python
labels = ["cat", "dog", "cat", "bird"]
label2idx = {l: i for i, l in enumerate(sorted(set(labels)))}   # set은 순서 없음 → sorted 필수
y = torch.tensor([label2idx[l] for l in labels])
idx2label = {i: l for l, i in label2idx.items()}
```
`set`을 정렬하지 않으면 실행마다 인덱스가 달라질 수 있습니다. 이것은 control plane(재현성) 이슈로 연결해서 설명하기 좋은 예입니다.

### 5-4. dict of tensors (모델과 배치)

```python
model.state_dict()                      # OrderedDict[str, Tensor]  ← 모델 가중치 자체가 dict
batch = {"input_ids": ids, "mask": mask, "label": y}
batch = {k: v.to(device) for k, v in batch.items()}   # 표준 패턴
```

### 5-5. DataLoader가 dict/tuple을 배치로 만드는 방식 (`default_collate`)

| `__getitem__` 반환 | 배치 결과 |
|---|---|
| `(x, y)` tuple | `[X_batch, y_batch]` |
| `{"x": ..., "y": ...}` | `{"x": X_batch, "y": y_batch}` |
| 스칼라 숫자 | 1차원 텐서로 변환 |
| 길이가 다른 텐서 | **에러** → `collate_fn` 직접 작성 |

```python
class DS(torch.utils.data.Dataset):
    def __init__(self, X, y):
        self.X, self.y = X, y
    def __len__(self): return len(self.X)
    def __getitem__(self, i):
        return {"x": self.X[i], "y": self.y[i]}
```

---

## 6. tuple, set 등

| 타입 | numpy/torch에서의 쓰임 |
|---|---|
| tuple | `shape`, `size`, 인덱싱에 사용 (`arr[1, 2]`는 사실 `arr[(1, 2)]`). list로 만들어도 변환은 되나 shape 지정은 tuple 관례 |
| set | 순서 없음 → **직접 변환 금지**, `sorted(list(s))` 후 변환 |
| range | `np.array(range(n))` 가능하지만 `np.arange(n)` 사용 |
| str | numpy `<U` 타입은 가능, **torch는 문자열 텐서 없음** → 정수 인코딩 필요 |

---

## 7. 연산자의 의미 차이

```python
[1, 2] + [3, 4]               # [1, 2, 3, 4]  (이어붙이기)
np.array([1, 2]) + [3, 4]     # array([4, 6]) (원소별 덧셈)
[1, 2] * 2                    # [1, 2, 1, 2]  (반복)
np.array([1, 2]) * 2          # array([2, 4])
```

**슬라이싱: view vs copy**

| | list | ndarray / Tensor |
|---|---|---|
| 기본 슬라이스 `a[1:3]` | **복사** | **view** (원본 공유) |
| fancy/boolean 인덱싱 `a[[0, 2]]`, `a[a>0]` | - | **복사** |

```python
a = np.arange(5)
b = a[1:3]
b[0] = 99
print(a)   # [0 99 2 3 4]  ← 원본이 바뀜
```
이 현상은 데이터 오염 버그의 대표적인 원인이라 시연을 권합니다. 필요하면 `.copy()` / `.clone()`을 사용합니다.

---

## 8. 성능 패턴 (Data Plane)

**규칙 1. 루프 안에서 배열을 키우지 말고, list에 모은 뒤 한 번에 변환합니다.**

```python
# 나쁨: 매번 새 배열을 만들어 O(n²)
out = np.array([])
for i in range(100_000):
    out = np.append(out, i)

# 좋음
buf = []
for i in range(100_000):
    buf.append(i)
out = np.array(buf)
```

**규칙 2. 원소별 파이썬 루프를 벡터화로 바꿉니다.**

```python
# 느림
y = [x**2 + 1 for x in arr]
# 빠름
y = arr**2 + 1
```

**규칙 3. 변환 횟수를 줄입니다.** Dataset의 `__getitem__` 안에서 매번 `torch.tensor(list)`를 만들기보다, 초기화 시 한 번에 ndarray/Tensor로 만들어 두고 인덱싱만 합니다.

---

## 9. Control Plane 연결: 무엇이 dict이고 무엇이 tensor여야 하나

| 구분 | 자료구조 | 예 |
|---|---|---|
| **Control plane** | dict, list, str (직렬화 가능한 순수 파이썬) | config(YAML→dict), 하이퍼파라미터, 로그, 메트릭 기록, label2idx |
| **Data plane** | ndarray, Tensor | 입력, 가중치, 그래디언트, 배치 |

두 plane의 경계에서 지켜야 할 규칙이 있습니다.

**① 로그에는 텐서를 넣지 않고 숫자로 바꿔서 넣습니다.**
```python
losses = []
for x, y in loader:
    loss = criterion(model(x), y)
    ...
    losses.append(loss)          # 나쁨: 계산 그래프가 계속 메모리에 남음 (메모리 누수)
    losses.append(loss.item())   # 좋음: 순수 float
```

**② config는 dict/YAML이 단일 진실 원천입니다.** 모델 코드에 숫자를 하드코딩하지 않습니다.
```python
cfg = {"lr": 1e-3, "batch_size": 32, "seed": 42, "dtype": "float32"}
dtype = getattr(torch, cfg["dtype"])
```

**③ 체크포인트는 dict 하나로 묶습니다.** 두 plane이 만나는 지점입니다.
```python
torch.save({
    "model": model.state_dict(),        # data plane
    "optimizer": optimizer.state_dict(),
    "epoch": epoch,                     # control plane
    "config": cfg,
    "metrics": history,                 # list[float]
}, "ckpt.pt")
```

---

## 10. 수업용 치트시트

| 하고 싶은 것 | 코드 |
|---|---|
| list → ndarray | `np.array(lst, dtype=np.float32)` |
| ndarray → list | `arr.tolist()` |
| list → Tensor | `torch.tensor(lst, dtype=torch.float32)` |
| tensor 리스트 → 한 텐서 | `torch.stack(ts)` / `torch.cat(ts)` |
| ndarray → Tensor (복사) | `torch.tensor(arr)` |
| ndarray → Tensor (공유) | `torch.from_numpy(arr)` |
| Tensor → ndarray | `t.detach().cpu().numpy()` |
| Tensor → Python 숫자 | `t.item()` (원소 1개) / `t.tolist()` |
| dict of lists → ndarray | `pd.DataFrame(d).to_numpy(np.float32)` |
| dict of tensors → device | `{k: v.to(dev) for k, v in d.items()}` |
| 가변 길이 → 배치 | `pad_sequence` 또는 `collate_fn` |

---

## 11. 이 주제를 1주차 수업으로 구성한다면 (3시간)

| 시간 | 내용 |
|---|---|
| 0:00~0:30 | 메모리 모델 시연 (list vs ndarray 크기·속도), ragged/혼합 타입 승격 실험 |
| 0:30~1:10 | list/tuple/set → ndarray → Tensor 변환, dtype 함정, view vs copy |
| 1:20~2:00 | dict 패턴 (pandas 경유, 매핑 테이블, dict 배치, default_collate) |
| 2:00~2:40 | 실습: "버그 사냥" (아래 참고) |
| 2:40~3:00 | control/data plane 경계 규칙 정리 |

**버그 사냥 실습 예시**: 아래 코드의 오류 6개를 찾아 고치게 합니다.
1. `np.array`로 만든 float64를 Linear에 넣어 dtype 에러 발생
2. ragged list 변환 실패
3. `list(arr)`를 JSON으로 저장하다 실패
4. 슬라이스 수정으로 원본 오염
5. 루프에서 `losses.append(loss)`로 메모리 증가
6. `set` 순서 비결정으로 label 인덱스가 실행마다 변경

학생들이 에러 메시지를 직접 읽고 원인을 추론하는 경험이 가장 오래 남습니다.

---

원하시면 위 내용을 바탕으로 **(a) 1주차 실습 노트북(문제 + 정답 포함)**, **(b) 버그 사냥용 코드 세트**, **(c) 수강생 배포용 요약 슬라이드**를 만들어 드리겠습니다. 어느 것부터 진행할까요?
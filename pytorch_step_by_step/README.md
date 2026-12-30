# PyTorch 단계별 실습 커리큘럼 (`pytorch_step_by_step`)

> **English version:** [README.en.md](README.en.md)

`torch_lab`의 전체 원본 폴더(`01_pytorch_intro` ~ `10_Vision_Transformer`, `09_text_processing` 포함)를 분석하여, **01단계부터 11단계까지 중복을 제거하고 최신 API/버그를 수정**한 통합 실습 커리큘럼입니다.

## 빠른 시작 (`uv`)

저장소 루트(`d:\builds\machine-lab`)에서 실행하세요.

```powershell
# 기본 실행 명령 (현재 루트 pyproject.toml 설정 기준)
uv run --no-sync python torch_lab/pytorch_step_by_step/01_intro/01_hello_pytorch.py

# 그래프 창 없이 PNG 파일만 저장하고 싶을 때 (--no-show)
uv run --no-sync python torch_lab/pytorch_step_by_step/01_intro/06_challenge_cpu_vs_gpu_benchmark.py --no-show
```

> **왜 `--no-sync`를 붙이나요?**  
> 현재 루트 `pyproject.toml`에 `uv_build` 빌드 설정이 들어 있으나 `src/machine_lab/__init__.py`가 없기 때문에 일반 `uv run python` 호출 시 패키지 빌드 오류가 발생합니다. `uv run --no-sync python` 또는 `uv run --no-project python`을 사용하면 이미 동기화된 `.venv`로 즉시 실행됩니다.

## 전체 커리큘럼 (11단계)

### Part A — 기초 ~ 딥러닝 핵심 (01~05단계, 루트 `.venv` 단독 실행 검증 완료)

| 단계 | 폴더 | 스크립트 수 | 학습 내용 | 학습 가이드 |
|---|---|---:|---|---|
| 1단계 | [`01_intro/`](01_intro/) | 7 | 환경/GPU 확인, 텐서 첫걸음, 동적 계산 그래프, 벤치마크 | [한국어](01_intro/README.md) · [English](01_intro/README.en.md) |
| 2단계 | [`02_tensor_basics/`](02_tensor_basics/) | 7 | 생성, 차원(0D~4D), 자료형, 브로드캐스팅, 마스킹, `matmul` | [한국어](02_tensor_basics/README.md) · [English](02_tensor_basics/README.en.md) |
| 3단계 | [`03_pytorch_basics/`](03_pytorch_basics/) | 10 | NumPy/PyTorch 선형·다중·비선형 회귀, 저장/재개, 이진 분류, XOR | [한국어](03_pytorch_basics/README.md) · [English](03_pytorch_basics/README.en.md) |
| 4단계 | [`04_deep_learning/`](04_deep_learning/) | 8 | 순전파/역전파, 활성화 함수, MNIST MLP/CNN, LR·Dropout 실험 | [한국어](04_deep_learning/README.md) · [English](04_deep_learning/README.en.md) |
| 5단계 | [`05_pytorch_advanced/`](05_pytorch_advanced/) | 7 | BatchNorm, 초기화, L1/L2/Weight Decay, Dropout, 클리핑, 증강 | [한국어](05_pytorch_advanced/README.md) · [English](05_pytorch_advanced/README.en.md) |

### Part B — NLP · 트랜스포머 · 비전 심화 (06~11단계, `.ipynb` 변환·병합·AST 정적 검증 완료)

| 단계 | 폴더 | `.py` 수 | 원본 폴더 매핑 | 핵심 내용 | 학습 가이드 |
|---|---|---:|---|---|---|
| 6단계 | [`06_tokenizer/`](06_tokenizer/) | 5 | `05_Tokenizer` | 공백/글자/자소, KoNLPy, NLTK/spaCy, SentencePiece BPE, WordPiece | [한국어](06_tokenizer/README.md) · [English](06_tokenizer/README.en.md) |
| 7단계 | [`07_embedding/`](07_embedding/) | 8* | `06_Embedding` + `09_text_processing`(일부) | N-gram/TF-IDF, Skip-gram, Word2Vec/fastText, RNN/LSTM/GRU, TextCNN | [한국어](07_embedding/README.md) · [English](07_embedding/README.en.md) |
| 8단계 | [`08_transformer/`](08_transformer/) | 9* | `07_transformer` + `09_text_processing`(BERT/Seq2Seq) | Self-Attention, Positional Encoding, Seq2Seq, BERT/KoELECTRA, GPT-2, BART, T5 | [한국어](08_transformer/README.md) · [English](08_transformer/README.en.md) |
| 9단계 | [`09_image_classification/`](09_image_classification/) | 4 | `08_Image_classification` | AlexNet, VGG-16 전이학습, ResNet-18~152 직접 구현, CAM/Grad-CAM | [한국어](09_image_classification/README.md) · [English](09_image_classification/README.en.md) |
| 10단계 | [`10_object_detection/`](10_object_detection/) | 6* | `09_Object_Detection` | Faster R-CNN, SSD, FCN, Mask R-CNN, YOLOv8-Pose | [한국어](10_object_detection/README.md) · [English](10_object_detection/README.en.md) |
| 11단계 | [`11_vision_transformer/`](11_vision_transformer/) | 5* | `10_Vision_Transformer` | ViT, Swin(상대 위치 편향), CvT 미세조정 | [한국어](11_vision_transformer/README.md) · [English](11_vision_transformer/README.en.md) |

> `*` 표시된 폴더는 중복 제거용 공통 유틸 모듈(`text_utils.py`, `hf_utils.py`, `coco_utils.py`, `vit_common.py`) 1개씩을 포함합니다.  
> Part B(06~11단계)의 일부 스크립트는 외부 패키지(`transformers`, `datasets`, `konlpy`, `gensim`, `pycocotools`, `ultralytics`, `timm` 등)와 별도 데이터셋이 필요하며, 실행 검증 대신 AST 구문·내용 검사를 완료했습니다. 각 단계의 README에서 필요한 패키지를 확인하세요.

## 심화 개념 문서 (`02_tensor_basics/`)
- Autograd 가이드: [한국어](02_tensor_basics/PyTorch_Autograd.md) · [English](02_tensor_basics/PyTorch_Autograd.en.md)
- MatMul 연산자 가이드: [한국어](02_tensor_basics/PyTorch_MatMul.md) · [English](02_tensor_basics/PyTorch_MatMul.en.md)

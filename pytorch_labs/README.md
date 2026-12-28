# PyTorch 학생 실습 코드

첨부된 `1장,2장,4장,7장,9장,11장.ipynb`의 코드 셀을 학생이 단계별로 실행하고 수정할 수 있도록 **99개의 개별 `.py` 파일**로 분리했습니다.

## 디렉터리 구성

- `01_pytorch_intro/` — 1장 파이토치 소개 및 설치
- `02_tensor_basics/` — 2장 텐서 생성, 연산, 인덱싱, NumPy/GPU 연동
- `04_deep_learning/` — 4장 순전파, 손실, 역전파, MNIST 분류, 튜닝
- `07_transformer_transfer_learning/` — 7장 Self-Attention, BERT, ResNet, ViT
- `09_text_processing/` — 9장 NLP, RNN/LSTM/GRU, BERT, Seq2Seq
- `11_reinforcement_learning/` — 11장 강화학습 개념, Q-Learning, DQN/정책 학습 예제

각 장 폴더의 `README.md`에 해당 장의 파일 목록과 원본 셀 번호를 정리했습니다.

## 설치

Python 3.10 또는 3.11 가상환경을 권장합니다.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux / WSL
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements-core.txt
```

7장·9장의 Hugging Face 실습:
```bash
pip install -r requirements-nlp.txt
```

11장 강화학습 실습:
```bash
pip install -r requirements-rl.txt
```

PyTorch의 CUDA 지원 여부는 GPU/드라이버/운영체제 조합에 따라 달라집니다. GPU 환경에서는 [PyTorch 공식 설치 안내](https://pytorch.org/get-started/locally/)에서 해당 환경에 맞는 설치 명령을 선택하세요. 위 requirements-core 설치가 CUDA 빌드를 보장하지는 않습니다.

## 실행 방법

프로젝트 루트에서 실행하는 것을 권장합니다.

```bash
python 02_tensor_basics/01_*.py
```

실제 파일명은 해당 장 README를 확인하세요. 파일별 실행:
```bash
python 경로/파일명.py
```

## 학생 실습 운영 권장

1. 파일 상단 설명과 코드를 읽고 먼저 실행합니다.
2. 주석의 예상 결과와 실제 출력을 비교합니다.
3. 입력 크기, 값, 학습률, epoch 등 한 가지 변수를 바꾸어 재실행합니다.
4. 결과가 바뀐 이유를 짧게 기록합니다.
5. 도전문제 파일은 TODO 또는 실험 조건을 학생이 완성하도록 활용합니다.

## 분리 및 호환성 관련 주의

- 원본 노트북의 코드 셀을 단위별 파일로 보존했습니다. 따라서 모든 파일이 완전한 독립 프로그램이라는 뜻은 아닙니다. 원본에서 이전 셀의 변수/클래스/데이터를 참조하는 셀은 앞선 실습 파일을 먼저 실행하거나 필요한 정의를 해당 파일에 가져와야 합니다.
- Colab 전용 `!pip install`, `!apt-get`, `%...` 명령은 `.py`에서 문법 오류가 나지 않도록 주석으로 변환했습니다. 패키지 설치는 터미널에서 수행하세요.
- 원본의 실습 순서와 교육적 예제를 가능한 한 유지했습니다. 모델 API, 패키지 버전, 데이터셋 URL 등에 따라 최신 환경에서 수정이 필요할 수 있습니다.
- 특히 강화학습의 `gym` 기반 코드는 구버전 API일 수 있으며, `gymnasium`과 완전히 호환된다고 보장하지 않습니다. BERT/ViT/ResNet 실습은 모델 다운로드 및 네트워크 연결이 필요할 수 있습니다.
- `TensorFlow` 소개 셀은 별도 TensorFlow 설치가 필요합니다. 필요한 경우 `pip install tensorflow`를 실행하세요.
- 파일들은 Python AST 구문 검사를 통과했습니다. 이는 런타임 의존성이나 학습 결과까지 검증했다는 뜻은 아닙니다.

## 파일 수

총 99개 Python 실습 파일, 6개 장별 README, 설치용 requirements 파일을 포함합니다.

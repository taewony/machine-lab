# 3단계: PyTorch 기초와 회귀/분류 모델 (`03_pytorch_basics`)

> **English version:** [README.en.md](README.en.md)  
> 원본 폴더: [`torch_lab/03_pytorch_basics/`](../../03_pytorch_basics/)

텐서 속성·장치 관리부터 시작해 **NumPy 선형 회귀 → PyTorch Autograd → `nn.Module` → 다중/비선형 회귀 → 모델 저장·체크포인트 → 이진 분류 → XOR(단층 퍼셉트론 vs MLP)**까지 핵심 워크플로우를 순서대로 익힙니다.

## 실습 순서

| 순서 | 파일명 | 핵심 개념 | 원본 매핑 |
|---|---|---|---|
| 1 | `01_tensor_props_and_devices.py` | 속성, reshape, 이식 가능한 CUDA/MPS/CPU | ex_3.01~3.08 |
| 2 | `02_unpaired_t_test.py` | 독립 표본 t-검정 (순수 NumPy 구현) | ex_3.09~3.10 |
| 3 | `03_linear_regression_numpy.py` | 순수 NumPy 경사 하강법 | ex_3.11~3.17 |
| 4 | `04_linear_regression_pytorch.py` | `zero_grad()`, `backward()`, `step()` 추적 | ex_3.18~3.25 |
| 5 | `05_linear_regression_nn_module.py` | `nn.Linear`, `nn.MSELoss` | ex_3.26~3.28 |
| 6 | `06_multiple_linear_regression.py` | `TensorDataset`, `DataLoader`, `bias=True/False` | ex_3.29~3.34 |
| 7 | `07_nonlinear_regression_dataset.py` | 커스텀 `Dataset`, `random_split`, 검증/테스트 | ex_3.35~3.46 |
| 8 | `08_save_load_and_checkpoint.py` | `state_dict` 안전 로드(`weights_only=True`), 체크포인트 재개 | ex_3.47~3.52 |
| 9 | `09_binary_classification.py` | `Sigmoid` + `BCELoss` 이진 분류 | ex_3.53~3.56 |
| 10 | `10_perceptron_vs_mlp_xor.py` | 단층 퍼셉트론 한계 vs MLP XOR 해결 | ex_3.57~3.59 |

실행 예시:

```powershell
uv run --no-sync python torch_lab/pytorch_step_by_step/03_pytorch_basics/04_linear_regression_pytorch.py
```

## 원본 대비 주요 수정 사항
- **누락된 CSV 자동 생성**: 원본의 `../datasets/non_linear.csv`, `binary.csv`, `perceptron.csv`가 없어도 `data/` 폴더에 합성 데이터를 자동 생성해 바로 실행됩니다.
- **scipy 의존성 제거**: `02_unpaired_t_test.py`는 순수 NumPy로 동작합니다(`scipy` 설치 시 교차 검증 출력).
- **PyTorch 2.x 호환성**: deprecated `torch.cuda.FloatTensor` 제거, `torch.load`의 `weights_only=True/False` 안전한 패턴과 `map_location=device` 명시.
- **체크포인트 버그 수정**: 원본 `ex_3.52`의 매 배치마다 출력하던 로그 버그를 에폭 단위로 수정.
- **정확한 기울기 설명**: `03_linear_regression_numpy.py`에 MSE 미분 계수 `2`가 학습률에 흡수되는 원리를 주석으로 명확히 설명.

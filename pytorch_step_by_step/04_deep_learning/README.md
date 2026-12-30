# 4단계: 딥러닝 모델 구축과 MNIST 실전 (`04_deep_learning`)

> **English version:** [README.en.md](README.en.md)  
> 원본 폴더: [`torch_lab/04_deep_learning/`](../../04_deep_learning/)

순전파 → 손실 계산 → 역전파 → 파라미터 업데이트의 딥러닝 핵심 루프를 이해하고, 활성화 함수와 **MNIST 손글씨 분류(MLP & CNN)**, **학습률/드롭아웃 하이퍼파라미터 실험**까지 완성합니다.

## 실습 순서

| 순서 | 파일명 | 핵심 개념 | 원본 매핑 |
|---|---|---|---|
| 1 | `01_pizza_price_and_manual_update.py` | 가중치·편향·오차 직관과 수동 업데이트 | 01, 04 (NameError 수정) |
| 2 | `02_forward_loss_and_backprop.py` | 순전파, MSE 손실, 스칼라/벡터 역전파 | 02, 03, 05, 06 |
| 3 | `03_training_loop_linear_model.py` | `nn.Module` + 표준 5단계 학습 루프 | 07, 16 |
| 4 | `04_activation_functions.py` | Sigmoid, Tanh, ReLU 비교 시각화 | 08, 09 |
| 5 | `05_mnist_dataset_and_dataloader.py` | MNIST 다운로드, 전처리, `DataLoader` | 10, 11 (NameError 수정) |
| 6 | `06_mnist_mlp_train_eval_analysis.py` | MLP 학습, 오답 분석, 혼동 행렬(순수 PyTorch) | 12, 14, 15 (버그 수정) |
| 7 | `07_challenge_lr_and_dropout.py` | 학습률 비교 & Dropout 과적합 실험 | 13, 17, 18 (버그 수정) |
| 8 | `08_challenge_super_cnn_mnist.py` | 98%+ 목표 고성능 CNN (`BatchNorm` + `StepLR`) | 19 (import/cm 수정) |

실행 예시:

```powershell
uv run --no-sync python torch_lab/pytorch_step_by_step/04_deep_learning/06_mnist_mlp_train_eval_analysis.py --no-show
uv run --no-sync python torch_lab/pytorch_step_by_step/04_deep_learning/08_challenge_super_cnn_mnist.py --epochs 5 --no-show
```

> MNIST 데이터는 최초 1회 실행 시 `torch_lab/pytorch_step_by_step/data/mnist/`에 다운로드되며 이후 재사용됩니다.

## 원본 대비 주요 수정 사항
- **의존성 분리**: `10→11`, `12→13`, `14→15`, `17→18→19` 전역 변수 의존을 제거해 모든 파일이 독립 실행됩니다.
- **scikit-learn 의존성 제거**: 혼동 행렬을 순수 PyTorch 텐서 연산(`index_add_`)으로 구현.
- **중요 버그 수정**:
  - `04_역전파.py`: 미정의 `size` 변수 수정.
  - `13_하이퍼파라미터_튜닝*.py`: 정확도(%)를 Loss로 라벨링하던 버그 수정.
  - `14_모델_정의.py`: `mask.nonzero().squeeze()`가 오답 1개일 때 0-d 텐서가 되어 순회 오류 나는 버그 수정.
  - `18_도전_02.py`: 하드코딩된 예시 막대 값(`[15, 8, 3, 12]`) 대신 실제 측정한 과적합 격차(Train − Test 정확도) 출력.

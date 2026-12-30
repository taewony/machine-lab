# 5단계: PyTorch 심화 기법 — 정규화·초기화·증강 (`05_pytorch_advanced`)

> **English version:** [README.en.md](README.en.md)  
> 원본 폴더: [`torch_lab/04_pytorch_advanced/`](../../04_pytorch_advanced/) (`.ipynb` 노트북 11개 → 독립 실행 `.py` 7개)

모델의 학습 안정성과 일반화 성능을 높이는 **배치 정규화(BatchNorm), 가중치 초기화, L1/L2 정칙화 & Weight Decay, Dropout, 그래디언트 클리핑, 텍스트·이미지 데이터 증강**을 추가 패키지 없이 바로 실행해 보며 학습합니다.

## 실습 순서

| 순서 | 파일명 | 핵심 개념 | 원본 매핑 |
|---|---|---|---|
| 1 | `01_batch_norm.py` | `nn.BatchNorm1d`, `train()` vs `eval()` 통계 | 예제 4.01~4.02 |
| 2 | `02_weight_initialization.py` | Xavier 초기화: 수동 vs `model.apply()` | 예제 4.03~4.04 |
| 3 | `03_regularization_l1_l2_wd.py` | L1, L2, `weight_decay` 비교 (희소성/노름) | 예제 4.05~4.07 |
| 4 | `04_dropout_train_vs_eval.py` | `Dropout`의 `train()` vs `eval()` 동작 차이 | 예제 4.08 |
| 5 | `05_gradient_clipping.py` | `clip_grad_norm_`로 기울기 폭주 제어 | 예제 4.09 |
| 6 | `06_text_augmentation.py` | 문자 삭제, 단어 스왑, 동의어, 예약어 치환 | 예제 4.10~4.15 |
| 7 | `07_image_augmentation.py` | 회전/크롭/아핀/색상/노이즈/Erasing/Mixup | 예제 4.16~4.24 |

실행 예시:

```powershell
uv run --no-sync python torch_lab/pytorch_step_by_step/05_pytorch_advanced/03_regularization_l1_l2_wd.py
uv run --no-sync python torch_lab/pytorch_step_by_step/05_pytorch_advanced/07_image_augmentation.py --no-show
```

## 원본 대비 주요 수정 사항
- **노트북 스니펫 → 완전한 실행 스크립트**: 원본 `4.05`, `4.06`, `4.07`, `4.09`의 불완전한 루프 코드를 데이터·모델·검증 출력까지 갖춘 실험으로 완성.
- **추가 설치 불필요**: `nlpaug`/`imgaug`/`transformers`/`nltk` 없이도 핵심 원리를 즉시 실행 가능.
- **이미지 자동 생성**: 누락된 `../datasets/images/cat.jpg`, `dog.jpg` 대신 `data/images/`에 합성 샘플 이미지를 생성하고, 원본 cell 2의 `ToTensor()` → `plt.imshow()` 차원 순서 버그(`C,H,W` vs `H,W,C`) 수정.

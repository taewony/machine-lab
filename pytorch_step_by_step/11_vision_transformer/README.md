# 11단계: 비전 트랜스포머 — ViT, Swin, CvT (`11_vision_transformer`)

> **English version:** [README.en.md](README.en.md)  
> 원본 폴더: [`torch_lab/10_Vision_Transformer/`](../../10_Vision_Transformer/) (노트북 7개 → 공통 유틸 1개 + 독립 `.py` 4개)

ViT, Swin Transformer(상대 위치 편향 + W-MSA/SW-MSA/PatchMerging), CvT의 FashionMNIST 미세조정 파이프라인을 `vit_common.py`로 통합했습니다.

## 파일 구성

| 파일명 | 핵심 개념 | 원본 매핑 | 추가 패키지 |
|---|---|---|---|
| `vit_common.py` | 공통 `subset_sampler`, Transform, Macro-F1, Trainer, 혼동 행렬 | 10.01~10.24 공통화 | `transformers` |
| `01_vit_fashion_mnist.py` | `google/vit-base-patch16-224-in21k` 구조 확인 & 미세조정 | 예제 10.01~10.09 | `transformers` |
| `02_swin_relative_position_bias.py` | Swin 2D 상대 위치 편향 인덱스 계산 | 예제 10.10~10.12 | 없음 |
| `03_swin_fashion_mnist.py` | `swin-tiny-patch4-window7-224` W-MSA/SW-MSA & 미세조정 | 예제 10.13~10.19 | `transformers` |
| `04_cvt_fashion_mnist.py` | `microsoft/cvt-21` Convolutional Attention & 미세조정 | 예제 10.20~10.24 | `transformers` |

## 원본 대비 주요 병합·최신 API 수정
- **3회 중복 제거**: `subset_sampler`, `collator`, `compute_metrics`, `TrainingArguments`, `confusion_matrix` 코드를 `vit_common.py`로 단일화.
- **최신 API 반영**:
  - `dataset.train_labels` → `dataset.targets`.
  - `TrainingArguments(evaluation_strategy=...)` → `eval_strategy=...`.
  - `Trainer(tokenizer=...)` → `processing_class=...`.
  - `evaluate`·`scikit-learn` 없이도 동작하도록 Macro-F1과 혼동 행렬을 순수 NumPy로 구현.
  - `ViT` 학습 스크립트(`10.08~10.09`)에 누락된 `ignore_mismatched_sizes=True` 추가.
  - `Swin` 구조 확인 시 `ViT` processor 대신 `Swin`용 `AutoImageProcessor`를 일관되게 사용.

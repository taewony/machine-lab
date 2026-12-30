# Stage 11: Vision Transformers — ViT, Swin & CvT (`11_vision_transformer`)

> **한국어 문서:** [README.md](README.md)  
> Original folder: [`torch_lab/10_Vision_Transformer/`](../../10_Vision_Transformer/) (7 notebooks → 1 shared helper + 4 `.py` scripts)

Unifies the duplicated FashionMNIST fine-tuning pipelines for **ViT**, **Swin Transformer**, and **CvT** into `vit_common.py`, plus a pure-PyTorch walkthrough of Swin's 2D relative position bias.

## Files

| File | Key Concepts | Original Ref | Extra Packages |
|---|---|---|---|
| `vit_common.py` | Shared `subset_sampler`, transforms, Macro-F1, Trainer, CM | Ex 10.01–10.24 | `transformers` |
| `01_vit_fashion_mnist.py` | `google/vit-base-patch16-224-in21k` inspect & fine-tune | Ex 10.01–10.09 | `transformers` |
| `02_swin_relative_position_bias.py` | Swin 2D relative position bias indexing | Ex 10.10–10.12 | None |
| `03_swin_fashion_mnist.py` | `swin-tiny-patch4-window7-224` W-MSA/SW-MSA & fine-tune | Ex 10.13–10.19 | `transformers` |
| `04_cvt_fashion_mnist.py` | `microsoft/cvt-21` convolutional attention & fine-tune | Ex 10.20–10.24 | `transformers` |

## Key Merges & Modern API Fixes
- Deduplicated `subset_sampler`, `collator`, `compute_metrics`, `TrainingArguments`, and confusion matrix plotting into `vit_common.py`.
- Updated `dataset.train_labels` → `dataset.targets`, `evaluation_strategy` → `eval_strategy`, and `Trainer(tokenizer=...)` → `processing_class=...`.
- Implemented Macro-F1 and confusion matrices in pure NumPy (no `evaluate` or `scikit-learn` required).
- Added missing `ignore_mismatched_sizes=True` to ViT fine-tuning and matched Swin's `AutoImageProcessor` properly.

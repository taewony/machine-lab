# PyTorch Step-by-Step Curriculum (`pytorch_step_by_step`)

> **한국어 문서:** [README.md](README.md)

A unified 11-stage PyTorch curriculum distilled from all `torch_lab` source folders (`01_pytorch_intro` through `10_Vision_Transformer`, including `09_text_processing`). Duplicate notebooks and scripts are merged cleanly, legacy/deprecated APIs are modernized, and every stage includes bilingual Korean & English learning guides.

## Quick Start (`uv`)

Run commands from the repository root (`d:\builds\machine-lab`):

```powershell
# Recommended command with the current root pyproject.toml layout
uv run --no-sync python torch_lab/pytorch_step_by_step/01_intro/01_hello_pytorch.py

# Save plots to outputs/ without opening GUI windows
uv run --no-sync python torch_lab/pytorch_step_by_step/01_intro/06_challenge_cpu_vs_gpu_benchmark.py --no-show
```

> **Why `--no-sync`?**  
> The root `pyproject.toml` currently declares `uv_build` without `src/machine_lab/__init__.py`, so plain `uv run python` fails trying to build the root package. Passing `--no-sync` (or `--no-project`) runs directly against the synced `.venv`.

## Full Curriculum (11 Stages)

### Part A — Foundations to Core Deep Learning (Stages 01–05, runtime-verified in root `.venv`)

| Stage | Folder | Scripts | Topics Covered | Guides |
|---|---|---:|---|---|
| 1 | [`01_intro/`](01_intro/) | 7 | Device/GPU check, first tensors, dynamic graphs, benchmarks | [한국어](01_intro/README.md) · [English](01_intro/README.en.md) |
| 2 | [`02_tensor_basics/`](02_tensor_basics/) | 7 | Creation, 0D–4D dims, dtypes, broadcasting, masks, `matmul` | [한국어](02_tensor_basics/README.md) · [English](02_tensor_basics/README.en.md) |
| 3 | [`03_pytorch_basics/`](03_pytorch_basics/) | 10 | NumPy/PyTorch regression, save/resume, binary class, XOR | [한국어](03_pytorch_basics/README.md) · [English](03_pytorch_basics/README.en.md) |
| 4 | [`04_deep_learning/`](04_deep_learning/) | 8 | Forward/backprop, activations, MNIST MLP/CNN, LR & Dropout | [한국어](04_deep_learning/README.md) · [English](04_deep_learning/README.en.md) |
| 5 | [`05_pytorch_advanced/`](05_pytorch_advanced/) | 7 | BatchNorm, init, L1/L2/WD, Dropout, clipping, augmentations | [한국어](05_pytorch_advanced/README.md) · [English](05_pytorch_advanced/README.en.md) |

### Part B — NLP, Transformers & Vision (Stages 06–11, converted, merged & AST-verified)

| Stage | Folder | `.py` Files | Source Folders | Key Topics | Guides |
|---|---|---:|---|---|---|
| 6 | [`06_tokenizer/`](06_tokenizer/) | 5 | `05_Tokenizer` | Word/char/jamo, KoNLPy, NLTK/spaCy, BPE, WordPiece | [한국어](06_tokenizer/README.md) · [English](06_tokenizer/README.en.md) |
| 7 | [`07_embedding/`](07_embedding/) | 8* | `06_Embedding` + `09_text_processing` (part) | N-gram/TF-IDF, Skip-gram, Word2Vec/fastText, RNN/LSTM/GRU, TextCNN | [한국어](07_embedding/README.md) · [English](07_embedding/README.en.md) |
| 8 | [`08_transformer/`](08_transformer/) | 9* | `07_transformer` + `09_text_processing` (BERT/Seq2Seq) | Self-Attention, Positional Encoding, Seq2Seq, BERT/KoELECTRA, GPT-2, BART, T5 | [한국어](08_transformer/README.md) · [English](08_transformer/README.en.md) |
| 9 | [`09_image_classification/`](09_image_classification/) | 4 | `08_Image_classification` | AlexNet, VGG-16 transfer learning, ResNet-18–152, CAM/Grad-CAM | [한국어](09_image_classification/README.md) · [English](09_image_classification/README.en.md) |
| 10 | [`10_object_detection/`](10_object_detection/) | 6* | `09_Object_Detection` | Faster R-CNN, SSD, FCN, Mask R-CNN, YOLOv8-Pose | [한국어](10_object_detection/README.md) · [English](10_object_detection/README.en.md) |
| 11 | [`11_vision_transformer/`](11_vision_transformer/) | 5* | `10_Vision_Transformer` | ViT, Swin (relative pos bias), CvT fine-tuning | [한국어](11_vision_transformer/README.md) · [English](11_vision_transformer/README.en.md) |

> `*` Folders include 1 shared utility module (`text_utils.py`, `hf_utils.py`, `coco_utils.py`, `vit_common.py`) to eliminate duplicated boilerplate.  
> Stages 06–11 require optional external packages (`transformers`, `datasets`, `konlpy`, `gensim`, `pycocotools`, `ultralytics`, `timm`, etc.) and/or external datasets; per request they were statically checked (AST + content review) without runtime execution.

## Deep-Dive Guides (`02_tensor_basics/`)
- Autograd Guide: [한국어](02_tensor_basics/PyTorch_Autograd.md) · [English](02_tensor_basics/PyTorch_Autograd.en.md)
- Matrix Multiplication Guide: [한국어](02_tensor_basics/PyTorch_MatMul.md) · [English](02_tensor_basics/PyTorch_MatMul.en.md)

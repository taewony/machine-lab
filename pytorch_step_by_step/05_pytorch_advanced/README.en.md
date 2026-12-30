# Stage 5: PyTorch Advanced Training Techniques (`05_pytorch_advanced`)

> **한국어 문서:** [README.md](README.md)  
> Original folder: [`torch_lab/04_pytorch_advanced/`](../../04_pytorch_advanced/) (11 `.ipynb` notebooks → 7 standalone `.py` scripts)

Learn the essential techniques that stabilize training and improve generalization: **Batch Normalization**, **Weight Initialization**, **L1 / L2 Regularization & Weight Decay**, **Dropout (`train` vs `eval`)**, **Gradient Clipping**, and **Text / Image Data Augmentation** — all runnable with zero extra packages.

## Step-by-Step Order

| # | Script | Key Concepts | Original Ref |
|---|---|---|---|
| 1 | `01_batch_norm.py` | `nn.BatchNorm1d`, `train()` vs `eval()` statistics | Ex 4.01–4.02 |
| 2 | `02_weight_initialization.py` | Xavier init: manual vs `model.apply()` | Ex 4.03–4.04 |
| 3 | `03_regularization_l1_l2_wd.py` | L1, L2, and `weight_decay` norm/sparsity comparison | Ex 4.05–4.07 |
| 4 | `04_dropout_train_vs_eval.py` | `Dropout` stochasticity in `train()` vs `eval()` | Ex 4.08 |
| 5 | `05_gradient_clipping.py` | Controlling exploding gradients with `clip_grad_norm_` | Ex 4.09 |
| 6 | `06_text_augmentation.py` | Char delete, word swap, synonym & reserved swap | Ex 4.10–4.15 |
| 7 | `07_image_augmentation.py` | Rotate/crop/affine/jitter/noise/erasing/Mixup grid | Ex 4.16–4.24 |

Example commands:

```powershell
uv run --no-sync python torch_lab/pytorch_step_by_step/05_pytorch_advanced/03_regularization_l1_l2_wd.py
uv run --no-sync python torch_lab/pytorch_step_by_step/05_pytorch_advanced/07_image_augmentation.py --no-show
```

## Key Fixes Compared to Original Notebooks
- **Complete runnable experiments**: Turned incomplete snippets (Ex 4.05, 4.06, 4.07, 4.09) into full, measurable experiments.
- **Zero extra dependencies**: Implemented pure Python/NumPy equivalents for `nlpaug` and `imgaug` concepts (with notes for optional installs).
- **Self-contained sample images & shape fix**: Generates `data/images/` samples automatically and fixes the `(C, H, W)` → `(H, W, C)` `plt.imshow()` bug from Ex 4.16–4.24 cell 2.

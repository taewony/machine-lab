# Stage 4: Deep Learning Fundamentals & MNIST (`04_deep_learning`)

> **한국어 문서:** [README.md](README.md)  
> Original folder: [`torch_lab/04_deep_learning/`](../../04_deep_learning/)

Build the full deep learning mental model: forward pass → loss → backpropagation → parameter update, activation functions, **MNIST classification (MLP & CNN)**, and controlled experiments on **learning rate** and **dropout**.

## Step-by-Step Order

| # | Script | Key Concepts | Original Ref |
|---|---|---|---|
| 1 | `01_pizza_price_and_manual_update.py` | Intuition for weights, bias, error, manual update | 01, 04 (fixed NameError) |
| 2 | `02_forward_loss_and_backprop.py` | Forward pass, MSE loss, scalar/vector backprop | 02, 03, 05, 06 |
| 3 | `03_training_loop_linear_model.py` | Standard 5-step PyTorch training loop | 07, 16 |
| 4 | `04_activation_functions.py` | Sigmoid, Tanh, ReLU comparison plots | 08, 09 |
| 5 | `05_mnist_dataset_and_dataloader.py` | MNIST download, transforms, `DataLoader` | 10, 11 (fixed NameError) |
| 6 | `06_mnist_mlp_train_eval_analysis.py` | MLP training, error analysis, confusion matrix | 12, 14, 15 (bugs fixed) |
| 7 | `07_challenge_lr_and_dropout.py` | Learning rate sweep & Dropout overfitting study | 13, 17, 18 (bugs fixed) |
| 8 | `08_challenge_super_cnn_mnist.py` | High-accuracy CNN (98%+ target, `BatchNorm`, `StepLR`) | 19 (imports/cm fixed) |

Example commands:

```powershell
uv run --no-sync python torch_lab/pytorch_step_by_step/04_deep_learning/06_mnist_mlp_train_eval_analysis.py --no-show
uv run --no-sync python torch_lab/pytorch_step_by_step/04_deep_learning/08_challenge_super_cnn_mnist.py --epochs 5 --no-show
```

> MNIST is downloaded once to `torch_lab/pytorch_step_by_step/data/mnist/` and cached for all subsequent scripts.

## Key Fixes Compared to Original Files
- **Standalone execution**: Eliminated cross-file global state dependencies (`10→11`, `12→13`, `14→15`, `17→18→19`).
- **No `scikit-learn` needed**: Implemented confusion matrices in pure PyTorch (`index_add_`).
- **Real bugs fixed**:
  - Fixed undefined `size` in the manual backprop example.
  - Fixed metric mismatch where test **accuracy** was plotted as "Final Loss".
  - Fixed `mask.nonzero().squeeze()` 0-d tensor iteration crash when a batch has 1 error.
  - Replaced hardcoded overfitting bar values (`[15, 8, 3, 12]`) with real measured `Train Acc - Test Acc` gaps.

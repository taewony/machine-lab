# Stage 3: PyTorch Basics, Regression & Classification (`03_pytorch_basics`)

> **한국어 문서:** [README.md](README.md)  
> Original folder: [`torch_lab/03_pytorch_basics/`](../../03_pytorch_basics/)

Walk through the complete foundational PyTorch modeling workflow: tensor properties and portable devices, NumPy gradient descent, PyTorch Autograd, `nn.Module`, `Dataset`/`DataLoader`, train/validation/test splits, safe checkpointing, binary classification, and solving XOR with an MLP.

## Step-by-Step Order

| # | Script | Key Concepts | Original Ref |
|---|---|---|---|
| 1 | `01_tensor_props_and_devices.py` | Properties, reshape, portable CUDA/MPS/CPU | ex_3.01–3.08 |
| 2 | `02_unpaired_t_test.py` | Unpaired t-test (pure NumPy) | ex_3.09–3.10 |
| 3 | `03_linear_regression_numpy.py` | Gradient descent from scratch in NumPy | ex_3.11–3.17 |
| 4 | `04_linear_regression_pytorch.py` | Step trace of `zero_grad()`, `backward()`, `step()` | ex_3.18–3.25 |
| 5 | `05_linear_regression_nn_module.py` | `nn.Linear` & `nn.MSELoss` | ex_3.26–3.28 |
| 6 | `06_multiple_linear_regression.py` | `TensorDataset`, `DataLoader`, `bias=True` vs `False` | ex_3.29–3.34 |
| 7 | `07_nonlinear_regression_dataset.py` | Custom `Dataset`, `random_split`, val/test eval | ex_3.35–3.46 |
| 8 | `08_save_load_and_checkpoint.py` | Safe `state_dict` loading & checkpoint resume | ex_3.47–3.52 |
| 9 | `09_binary_classification.py` | Binary classification (`Sigmoid` + `BCELoss`) | ex_3.53–3.56 |
| 10 | `10_perceptron_vs_mlp_xor.py` | Single-layer perceptron vs MLP on XOR | ex_3.57–3.59 |

Example command:

```powershell
uv run --no-sync python torch_lab/pytorch_step_by_step/03_pytorch_basics/04_linear_regression_pytorch.py
```

## Key Fixes Compared to Original Files
- **Self-contained synthetic datasets**: Automatically generates `data/non_linear.csv`, `data/binary.csv`, and XOR data (original `../datasets/*.csv` files were missing).
- **No `scipy` required**: `02_unpaired_t_test.py` runs with pure NumPy (and cross-checks against `scipy` if installed).
- **PyTorch 2.x compatibility**: Replaced deprecated `torch.cuda.FloatTensor`, added `map_location=device`, and demonstrated `weights_only=True` for `state_dict` loading.
- **Checkpoint loop fix**: Fixed per-batch logging bug from `ex_3.52`.

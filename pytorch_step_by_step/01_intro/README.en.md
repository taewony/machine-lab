# Stage 1: PyTorch Introduction & First Steps (`01_intro`)

> **한국어 문서:** [README.md](README.md)  
> Original folder: [`torch_lab/01_pytorch_intro/`](../../01_pytorch_intro/)

In this stage you verify your PyTorch environment and get hands-on experience with **tensors**, **dynamic computational graphs (Autograd)**, and **CPU vs GPU performance**.

## How to Run

Run each script from the repository root (`d:\builds\machine-lab`):

```powershell
uv run --no-sync python torch_lab/pytorch_step_by_step/01_intro/01_hello_pytorch.py
```

> Note: The root `pyproject.toml` currently declares a `uv_build` package layout without `src/machine_lab/__init__.py`, so use `--no-sync` (or `--no-project`) with `uv run python`.

## Step-by-Step Order

| # | Script | Key Concepts | Original Ref |
|---|---|---|---|
| 1 | `01_hello_pytorch.py` | First tensor, addition & element-wise multiplication | 04, 09, 10 |
| 2 | `02_device_and_gpu_check.py` | PyTorch version, portable CUDA/MPS/CPU check | 06 (fixed), 11 |
| 3 | `03_tensor_first_steps.py` | 0D/1D/2D tensors, broadcasting, GPU speedup, Autograd | 07 |
| 4 | `04_autograd_dynamic_graph.py` | Scalar/vector autograd, optional TensorFlow note | 01, 02, 03, 08 |
| 5 | `05_matplotlib_korean_font.py` | Cross-OS Korean font detection with English fallback | 12, 13 (fixed) |
| 6 | `06_challenge_cpu_vs_gpu_benchmark.py` | CPU vs GPU matrix multiplication benchmark | 14 (Challenge 01) |
| 7 | `07_challenge_conditional_autograd.py` | Dynamic `if` vs vectorized `torch.where` autograd | 15 (Challenge 02) |

Pass `--no-show` to save plots to `outputs/` without blocking on a GUI window:

```powershell
uv run --no-sync python torch_lab/pytorch_step_by_step/01_intro/06_challenge_cpu_vs_gpu_benchmark.py --no-show
```

## Key Takeaways

### 1. Dynamic Computational Graphs (Define-by-Run)
PyTorch builds the computational graph dynamically as Python code executes. Standard control flow (`if`, `for`) works naturally with `backward()`.

### 2. Accurate GPU Timing
CUDA operations are **asynchronous**. Always run a warm-up pass and wrap timings with `torch.cuda.synchronize()` so you measure actual GPU compute time rather than kernel launch overhead.

## Fixes Compared to Original Files
- Fixed missing `f`-string prefix in `06_import_torch.py`.
- Made `tensorflow` optional so scripts run cleanly without extra installs.
- Added missing `import matplotlib.pyplot as plt` in the font test script.
- Used `sum()` instead of `mean()` in `07_challenge_conditional_autograd.py` so autograd gradients match analytical derivatives directly (`dy_i/dx_i`).

## Try It Yourself
1. Compare the `dtype` of `torch.tensor([1, 2, 3])` vs `torch.tensor([1.0, 2.0, 3.0])`.
2. Run `06_challenge_cpu_vs_gpu_benchmark.py --sizes 100 500 1000 2000 --no-show` and record how GPU speedup scales with matrix size.
3. Change the positive branch in `07_challenge_conditional_autograd.py` to `x**3` and update the analytical derivative to `3 * x**2` to verify zero error.

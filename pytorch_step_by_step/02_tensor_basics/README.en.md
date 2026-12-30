# Stage 2: Tensor Basics & Operations (`02_tensor_basics`)

> **한국어 문서:** [README.md](README.md)  
> Original folder: [`torch_lab/02_tensor_basics/`](../../02_tensor_basics/)

Master PyTorch's core data structure — the **Tensor**: creation helpers, real-world meaning of 0D–4D shapes, `dtype` conversions, broadcasting, indexing & boolean masking, shape manipulation, NumPy/GPU interop, and the matrix multiplication family (`matmul`, `mm`, `bmm`, `mv`, `dot`).

## Step-by-Step Order

| # | Script | Key Concepts | Original Ref |
|---|---|---|---|
| 1 | `01_tensor_creation_and_dims.py` | Tensor constructors, 0D–4D meanings | 01, 02 (fixed missing import) |
| 2 | `02_dtypes_and_arithmetic.py` | Dtype casting, element-wise & scalar math | 03, 04 |
| 3 | `03_broadcasting.py` | Broadcasting rules and failure cases | 05, 21 |
| 4 | `04_indexing_slicing_masking.py` | Indexing, slicing, boolean masks | 06–09 (fixed NameError), 22 |
| 5 | `05_reshape_cat_stack_permute.py` | `cat`/`stack`/`split`/`permute`/`squeeze` | 10 (fixed missing import), 23 |
| 6 | `06_numpy_and_device_interop.py` | NumPy memory sharing, `.detach().cpu().numpy()` | 11–18 (fixed NameErrors) |
| 7 | `07_challenge_matmul_and_race.py` | `dot`/`mv`/`mm`/`bmm`/`matmul` & CPU vs GPU | 20, 21, 24 |

Example command:

```powershell
uv run --no-sync python torch_lab/pytorch_step_by_step/02_tensor_basics/01_tensor_creation_and_dims.py
```

## Deep-Dive Guides
- Autograd Guide: [한국어](PyTorch_Autograd.md) | [English](PyTorch_Autograd.en.md)
- MatMul Guide: [한국어](PyTorch_MatMul.md) | [English](PyTorch_MatMul.en.md)

## Key Pitfalls to Remember
1. **Shared Memory**: `torch.from_numpy(arr)` shares CPU memory with NumPy; use `torch.tensor(arr)` when you need an independent copy.
2. **GPU Tensor → NumPy**: Always use `.detach().cpu().numpy()` before converting to NumPy.
3. **`reshape` vs `view`**: Transposed tensors are non-contiguous, so `.view()` may fail; prefer `.reshape()` or `.contiguous().view()`.
4. **`torch.cat` vs `torch.stack`**: `cat` joins along an existing dimension (same rank); `stack` inserts a new dimension (rank + 1).

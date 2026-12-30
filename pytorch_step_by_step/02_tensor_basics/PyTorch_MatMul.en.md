# PyTorch Matrix Multiplication Guide (English)

> **한국어 문서:** [PyTorch_MatMul.md](PyTorch_MatMul.md)

PyTorch provides a general-purpose operator (`torch.matmul` / `@`) alongside strictly typed dimension-specific operators (`mm`, `bmm`, `mv`, `dot`).

## 1. Quick Reference

| Operator | Input Rank | Batch Broadcasting | Typical Use |
|---|---|---|---|
| `torch.matmul(A, B)` / `A @ B` | Any (≥1D) | Yes | General-purpose |
| `torch.mm(A, B)` | Exactly 2D × 2D | No | Strict 2D matmul |
| `torch.bmm(A, B)` | Exactly 3D × 3D | No (batch dims must match) | Batched matmul (e.g., attention) |
| `torch.mv(M, v)` | 2D × 1D | No | Matrix-vector product |
| `torch.dot(a, b)` | 1D × 1D | No | Inner product (scalar) |
| `torch.addmm(bias, A, B)` | 2D × 2D + bias | No | Fused `bias + A @ B` |
| `F.linear(x, W, b)` | Any × 2D | Yes | `x @ W.T + b` inside `nn.Linear` |

## 2. How `torch.matmul` Dispatches by Dimension
- **1D × 1D**: Dot product → scalar `()`
- **2D × 2D**: Standard matrix multiplication `(n, m) @ (m, p) -> (n, p)`
- **1D × 2D**: Prepends a `1` to the vector, multiplies, then squeezes it back out
- **2D × 1D**: Matrix-vector product `(n, m) @ (m,) -> (n,)`
- **≥3D**: Treats the **last 2 dimensions** as matrices and **broadcasts leading batch dimensions** right-to-left (equal or `1`).

## 3. Practical Tips
- **Shape safety**: Prefer `mm` or `bmm` when you want an immediate error on unintended broadcasting.
- **Contiguity**: Non-contiguous tensors (after slicing/transposing) can slow down batched matmuls. Call `.contiguous()` when a tensor is reused repeatedly.
- **`nn.Linear` weight shape**: `nn.Linear(in_features, out_features)` stores weights as `(out_features, in_features)` and computes `x @ W.T + b`.
- **Autograd rule**: For `C = A @ B`, gradients flow as `dL/dA = (dL/dC) @ B.T` and `dL/dB = A.T @ (dL/dC)`. Broadcasted batch dimensions are summed back to the original shape automatically.

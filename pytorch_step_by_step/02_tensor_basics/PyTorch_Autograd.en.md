# PyTorch Autograd Guide (English)

> **한국어 문서:** [PyTorch_Autograd.md](PyTorch_Autograd.md)

Autograd is PyTorch's automatic differentiation engine that powers backpropagation in neural networks.

## 1. Core Concepts
- **Dynamic Computational Graph**: Built at runtime during the forward pass, so standard Python control flow (`if`, loops) is tracked automatically.
- **Opt-in Tracking**: Add `requires_grad=True` on floating-point or complex tensors to track operations.

```python
import torch

x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x ** 2 + 3 * x
z = y.sum()
z.backward()
print(x.grad)  # tensor([5., 7., 9.])  -> d(x^2 + 3x)/dx = 2x + 3
```

## 2. Gradient Accumulation & Resetting
Calling `.backward()` **accumulates** gradients into leaf tensors' `.grad` rather than overwriting them. Always zero gradients before the next step in training loops:

```python
optimizer.zero_grad()  # or x.grad.zero_()
loss.backward()
optimizer.step()
```

For non-scalar outputs, pass a gradient tensor of the same shape (or reduce to a scalar via `.sum()` / `.mean()`):

```python
x = torch.randn(3, requires_grad=True)
y = x * 2
y.backward(torch.ones_like(y))
```

## 3. Controlling Gradient Tracking
| API | Purpose |
|---|---|
| `tensor.detach()` | Returns a tensor sharing storage with `requires_grad=False` (cuts the graph) |
| `torch.no_grad()` | Disables gradient tracking inside a context (saves memory during evaluation) |
| `torch.inference_mode()` | Stricter/faster inference mode removing autograd metadata |
| `torch.enable_grad()` | Re-enables tracking temporarily inside a `no_grad()` block |

## 4. Custom `torch.autograd.Function`
Implement static `forward(ctx, ...)` and `backward(ctx, grad_output)` methods, saving intermediate tensors with `ctx.save_for_backward(...)`. Verify custom derivatives using `torch.autograd.gradcheck` with `torch.double`.

## 5. Higher-Order Derivatives & Functional API
- Pass `create_graph=True` to `.backward()` to differentiate through gradients (e.g., meta-learning, physics-informed losses).
- Use `torch.autograd.functional` (`jacobian`, `hessian`, `jvp`, `vjp`, `hvp`) for higher-level derivative computations.

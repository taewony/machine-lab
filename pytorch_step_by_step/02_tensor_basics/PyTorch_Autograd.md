# PyTorch Autograd 체계적 가이드

Autograd는 PyTorch의 자동 미분 엔진으로, 신경망 학습의 핵심인 역전파(backpropagation)를 구현합니다. 이 가이드는 기본 개념부터 커스텀 함수, 고차 미분, 실전 주의사항까지 체계적으로 정리합니다.

---

## 1. Autograd의 핵심 개념

### 1.1 동적 계산 그래프(Dynamic Computational Graph)

PyTorch의 Autograd는 **런타임에 계산 그래프를 동적으로 구축**합니다. 이는 `if` 분기나 가변 길이 루프가 포함된 모델에서도 그래디언트가 정확히 추적된다는 의미입니다. 이전 실습에서 다룬 조건부 연산(`if x > 0: ...`)이 바로 이 특성을 활용한 예입니다.

### 1.2 최소한의 코드 변경

Autograd는 기존 코드에 `requires_grad=True` 키워드만 추가하면 동작합니다. float, double, half, bfloat16 및 복소수 타입을 지원합니다.

```python
import torch

x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x ** 2 + 3 * x
z = y.sum()
z.backward()
print(x.grad)  # tensor([5., 7., 9.])  → d(x²+3x)/dx = 2x+3
```

---

## 2. 기본 사용법

### 2.1 `requires_grad` 설정

텐서 생성 시 또는 나중에 `requires_grad_(True)`로 설정할 수 있습니다. `requires_grad=True`인 텐서는 계산 이력을 추적하며, **리프 텐서(leaf tensor)** 의 `.grad`에 그래디언트가 누적됩니다.

```python
x = torch.randn(3, 3)
x.requires_grad_(True)          # 나중에 설정
# 또는
x = torch.randn(3, 3, requires_grad=True)
```

### 2.2 `backward()`와 `.grad`

스칼라 출력에 대해 `backward()`를 호출하면 모든 리프 텐서의 `.grad`가 채워집니다. `.grad`는 처음에는 `None`이며, 첫 `backward()` 호출 시 텐서로 생성됩니다.

```python
x = torch.tensor(2.0, requires_grad=True)
y = x ** 3
y.backward()
print(x.grad)        # tensor(12.)  → 3x² = 12
```

**그래디언트 누적 주의**: `backward()`는 `.grad`를 **덮어쓰지 않고 누적**합니다. 따라서 반복 학습 시 `optimizer.zero_grad()` 또는 `x.grad.zero_()`로 초기화해야 합니다.

```python
x.grad.zero_()       # 또는 optimizer.zero_grad()
```

### 2.3 비스칼라 출력의 `backward()`

스칼라가 아닌 출력에 `backward()`를 호출하려면 `gradient` 인자로 출력과 동일한 shape의 텐서를 전달해야 합니다.

```python
x = torch.randn(3, requires_grad=True)
y = x * 2
y.backward(torch.ones_like(y))   # 각 원소에 1을 곱해 합산
```

---

## 3. 그래디언트 제어: `detach`, `no_grad`, `enable_grad`

### 3.1 `detach()`

텐서를 계산 그래프에서 분리하여 **그래디언트 추적을 중단**합니다. 값을 공유하지만 `requires_grad=False`인 새 텐서를 반환합니다.

```python
x = torch.tensor(2.0, requires_grad=True)
y = x ** 2
z = y.detach()        # z.requires_grad == False
# z를 통한 역전파는 x에 도달하지 않음
```

`detach()`는 로그 출력, 시각화, 또는 그래디언트가 흐르지 않아야 하는 중간값 저장에 유용합니다.

### 3.2 `torch.no_grad()`

**추론(inference) 시 메모리를 절약**하기 위해 그래디언트 계산을 비활성화합니다. 이 모드에서는 입력이 `requires_grad=True`여도 모든 연산 결과가 `requires_grad=False`가 됩니다.

```python
with torch.no_grad():
    y = model(x)      # 계산 그래프가 생성되지 않음 → 메모리 절약
```

`no_grad()`는 **스레드 로컬(thread-local)** 컨텍스트 매니저입니다.

### 3.3 `torch.enable_grad()`

`no_grad()` 컨텍스트 내부에서 일시적으로 그래디언트 계산을 **재활성화**합니다. 데코레이터로도 사용 가능합니다.

```python
with torch.no_grad():
    with torch.enable_grad():
        y = x * 2     # 이 블록에서는 그래디언트 추적
```

### 3.4 `torch.inference_mode()`

`no_grad()`보다 더 엄격한 추론 전용 모드로, **autograd 메타데이터를 완전히 제거**하여 오버헤드를 최소화합니다. 추론 전용 텐서는 이후 autograd 연산에 사용할 수 없으므로 주의가 필요합니다.

---

## 4. 커스텀 Autograd Function

PyTorch에 없는 연산을 정의하거나, **성능 최적화를 위해 backward 계산을 커스터마이징**할 때 `torch.autograd.Function`을 서브클래싱합니다.

### 4.1 기본 구조

`forward()`와 `backward()`를 `@staticmethod`로 구현합니다.

```python
class LegendrePolynomial3(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)          # backward에서 쓸 텐서 저장
        return 0.5 * (5 * input ** 3 - 3 * input)

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        return grad_output * 1.5 * (5 * input ** 2 - 1)  # P3'(x) = 1.5(5x²-1)
```

- **`ctx.save_for_backward()`**: backward에서 필요한 텐서를 저장. 텐서가 아닌 객체는 `ctx.attr = value`로 직접 저장 가능합니다.
- **`backward()`의 반환값**: `forward()`의 입력 개수와 **정확히 같은 개수**의 그래디언트를 반환해야 합니다.

### 4.2 `gradcheck`로 검증

커스텀 `backward()`가 수학적으로 올바른지 **수치 미분(finite difference)과 비교**하여 검증합니다. `gradgradcheck()`는 2차 미분까지 검증합니다.

```python
from torch.autograd import gradcheck

x = torch.randn(4, dtype=torch.double, requires_grad=True)  # double 정밀도 필수
test = gradcheck(LegendrePolynomial3.apply, (x,), eps=1e-6, atol=1e-4)
print(test)  # True면 통과
```

> **주의**: `gradcheck`는 기본적으로 **double 정밀도**를 가정하므로, `FloatTensor`에서는 실패할 가능성이 높습니다. 또한 메모리가 겹치는 텐서(`expand()` 등)에서는 실패할 수 있습니다.

---

## 5. 고급 주제

### 5.1 고차 미분(Higher-Order Derivatives)

`create_graph=True`를 `backward()`에 전달하면 **그래디언트 계산 자체도 미분 가능**해집니다.

```python
x = torch.tensor(2.0, requires_grad=True)
y = x ** 3
y.backward(create_graph=True)
grad1 = x.grad                     # 3x² = 12
grad1.backward()                   # 2차 미분
print(x.grad)                      # 6x = 12  (누적됨에 주의)
```

고차 미분은 메타러닝, 물리 기반 손실, 정규화 항 등에 활용됩니다.

### 5.2 Forward-Mode AD (베타)

PyTorch는 **forward-mode 자동 미분**도 지원합니다(현재 베타 API). backward-mode가 출력에서 입력으로 역전파하는 반면, forward-mode는 입력에서 출력으로 **tangent(접선) 벡터**를 전파합니다.

```python
from torch.autograd import forward_ad

with forward_ad.dual_level():
    x = torch.tensor(2.0)
    tangent = torch.tensor(1.0)
    dual_x = forward_ad.make_dual(x, tangent)
    dual_y = dual_x ** 3
    value, tangent_out = forward_ad.unpack_dual(dual_y)
    # tangent_out ≈ 3x² = 12
```

입력 차원이 출력 차원보다 작을 때(예: Jacobian-vector product) backward-mode보다 효율적입니다.

### 5.3 Functional Higher-Level API

`torch.autograd.functional`은 Jacobian, Hessian, HVP 등을 **고수준 API**로 제공합니다(베타).

```python
from torch.autograd.functional import jacobian, hessian, hvp

def f(x):
    return torch.stack([x[0]**2, x[1]**3, x[0]*x[1]])

x = torch.tensor([2.0, 3.0], requires_grad=True)
J = jacobian(f, x)          # 3×2 Jacobian
H = hessian(lambda v: v.pow(3).sum(), x)  # Hessian
```

| 함수 | 설명 |
|---|---|
| `jacobian(func, inputs)` | 함수의 Jacobian 행렬 계산 |
| `hessian(func, inputs)` | 스칼라 함수의 Hessian 행렬 계산 |
| `jvp(func, inputs, v)` | Jacobian-vector product (forward-mode) |
| `vjp(func, inputs, v)` | vector-Jacobian product (backward-mode) |
| `hvp(func, inputs, v)` | Hessian-vector product |

---

## 6. 실전 팁과 주의사항

### 6.1 그래디언트 초기화

`backward()`는 `.grad`를 **누적**하므로, 학습 루프에서는 반드시 초기화합니다.

```python
optimizer.zero_grad()      # 모델 파라미터 전체 초기화
loss.backward()
optimizer.step()
```

### 6.2 조건부 연산과 Autograd

Python의 `if` 문은 **스칼라 텐서**에서만 사용 가능하며, 텐서 값이 확정된 상태에서 그래프가 분기됩니다. 배치 처리에서는 `torch.where()`로 벡터화해야 합니다(이전 실습 참조). Autograd는 두 방식 모두에서 올바른 그래디언트를 계산합니다.

```python
# 스칼라 분기 (동적 그래프)
def f(x):
    if x > 0:
        return x ** 2
    return torch.abs(x)

# 벡터화 분기 (배치 처리)
def f_vec(x):
    return torch.where(x > 0, x ** 2, torch.abs(x))
```

### 6.3 메모리 관리

- **추론 시 `torch.no_grad()` 또는 `torch.inference_mode()` 사용**: 계산 그래프가 생성되지 않아 메모리가 절약됩니다.
- **긴 시퀀스/대형 모델**: `checkpoint`(activation checkpointing)으로 중간 활성화를 재계산하여 메모리를 절약할 수 있습니다.
- **`detach()`로 불필요한 그래프 절단**: 로그 저장, 시각화, 또는 그래디언트가 흐르지 않아야 하는 값에 사용합니다.

### 6.4 `create_graph=True` 사용 시 주의

`create_graph=True`로 `backward()`를 호출하면 `.grad`가 **새 텐서로 교체**되며, 기존 `.grad`의 stride와 일치하지 않을 수 있습니다. 고차 미분을 반복할 때는 `.grad` 누적 동작을 명시적으로 관리해야 합니다.

---

## 요약

| 주제 | 핵심 API | 용도 |
|---|---|---|
| 기본 추적 | `requires_grad=True` | 그래디언트 계산 대상 지정 |
| 역전파 | `.backward()` | 그래디언트 계산 및 `.grad` 누적 |
| 그래프 절단 | `.detach()` | 특정 경로의 그래디언트 차단 |
| 추론 모드 | `torch.no_grad()` / `inference_mode()` | 메모리 절약, 그래프 생성 방지 |
| 모드 재활성화 | `torch.enable_grad()` | `no_grad` 내부에서 추적 재개 |
| 커스텀 연산 | `torch.autograd.Function` | 사용자 정의 forward/backward |
| 검증 | `gradcheck` / `gradgradcheck` | 수치 미분과 비교 검증 |
| 고차 미분 | `backward(create_graph=True)` | 2차 이상 미분 |
| 고수준 API | `torch.autograd.functional` | Jacobian, Hessian, HVP |

Autograd의 핵심은 **"계산 이력을 동적으로 추적하고, 역전파 시 체인 룰을 자동 적용"** 하는 것입니다. 이 기본 원리를 이해하면 조건부 연산, 커스텀 함수, 고차 미분 등 어떤 고급 기능도 일관된 관점에서 다룰 수 있습니다.
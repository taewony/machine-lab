PyTorch의 벡터·행렬 연산은 크게 **`torch.matmul`(범용)** 과 **차원이 고정된 전용 함수들(`mm`, `bmm`, `mv`, `dot`)** 로 나뉩니다. 이 둘의 관계를 이해하는 것이 핵심입니다: `matmul`은 입력 차원에 따라 내부적으로 `dot`/`mv`/`mm`/`bmm`으로 분기하며, batch 차원에 대해 **방송(broadcasting)** 을 지원합니다.

---

## 1. 한눈에 보는 연산자 지도

| 연산자 | 입력 차원 | batch 차원 처리 | 방송 지원 | 대표 용도 |
|---|---|---|---|---|
| `torch.matmul(A, B)` / `A @ B` | 임의 (≥1D) | 방송 | ✅ | 범용, 대부분의 경우 |
| `torch.mm(A, B)` | **정확히 2D × 2D** | 없음 | ❌ | 순수 행렬곱, shape 검증 엄격 |
| `torch.bmm(A, B)` | **정확히 3D × 3D** | 명시적, **동일해야 함** | ❌ | attention의 `Q @ Kᵀ` |
| `torch.mv(M, v)` | 2D × 1D | 없음 | ❌ | 행렬-벡터 곱 |
| `torch.dot(a, b)` | 1D × 1D | 없음 | ❌ | 내적(스칼라) |
| `torch.addmm(bias, A, B)` | 2D × 2D + bias | 없음 | ❌ | `bias + A@B` 융합 |
| `torch.baddbmm(bias, A, B)` | 3D × 3D + bias | 명시적 | ❌ | batched `bias + A@B` |
| `F.linear(x, W, b)` | 임의 × 2D | 방송 | ✅ | `x @ W.T + b`, `nn.Linear` 내부 |

`matmul` 계열이 **전체 FLOPs의 약 90%** 를 차지할 정도로 딥러닝의 핵심 연산이며, 이들 연산자의 차이는 결국 **batch 차원을 어떻게 다루는가**에 집중됩니다.

---

## 2. `torch.matmul`의 차원별 동작 규칙

`matmul`은 입력의 차원에 따라 다음과 같이 동작합니다.

### 2.1 1D × 1D → 내적(스칼라)

두 텐서가 모두 1차원이면 **내적**을 반환하며 결과는 0차원 스칼라 텐서입니다. 이 경우 `out` 파라미터는 지원되지 않습니다.

```python
a = torch.randn(3)
b = torch.randn(3)
torch.matmul(a, b).shape       # torch.Size([])
```

### 2.2 2D × 2D → 행렬곱

둘 다 2차원이면 `(n × m) @ (m × p) → (n × p)` 행렬곱을 수행합니다.

### 2.3 1D × 2D → 차원을 **앞에** 1을 붙여 행렬곱 후 제거

첫 인자가 1차원이면 차원 **앞에** `1`을 prepend하여 `(1 × n) @ (n × m)`으로 계산한 뒤, 그 차원을 제거합니다.

```python
v = torch.randn(4)            # (4,)
M = torch.randn(4, 3)         # (4, 3)
(v @ M).shape                 # (3,)  ← (1,4)@(4,3)=(1,3) → squeeze
```

### 2.4 2D × 1D → 행렬-벡터 곱

첫 인자가 2차원, 둘째가 1차원이면 행렬-벡터 곱을 반환합니다.

### 2.5 N-D(≥3D) → 배치 행렬곱 + 방송

적어도 하나의 인자가 3차원 이상이면 **배치 행렬곱**을 수행합니다. 이때 규칙은 다음과 같습니다:

- **마지막 2차원만** 행렬 차원으로 취급하여 행렬곱
- **앞의 N-2 차원(batch 차원)은 방송 규칙**에 따라 정렬
- 1차원 인자는 목적에 맞게 차원을 **prepend**(첫 인자) 또는 **append**(둘째 인자)한 뒤 결과에서 제거

```python
# (j × 1 × n × m) @ (k × m × p)  →  (j × k × n × p)
A = torch.randn(8, 1, 16, 64)   # batch=(8,1), matrix=(16,64)
B = torch.randn(4, 64, 32)      # batch=(4,),  matrix=(64,32)
(A @ B).shape                   # (8, 4, 16, 32)  ← batch (8,1)과 (4,)가 방송

# 배치 행렬 × 방송된 벡터
A = torch.randn(10, 3, 4)
v = torch.randn(4)
(A @ v).shape                   # (10, 3)
```

> **핵심**: `matmul`은 "**마지막 2차원 = 행렬, 그 앞 = batch(방송)**" 이라는 단일 규칙으로 모든 차원을 처리합니다.

---

## 3. 전용 함수들: 언제 `mm`/`bmm`/`mv`/`dot`을 쓰는가

### 3.1 `torch.mm` — 엄격한 2D 행렬곱

`(n × m) @ (m × p) → (n × p)` 를 수행하며, **방송을 지원하지 않습니다**. 차원은 **정확히 2차원**이어야 하며, 1차원이나 3차원을 넣으면 오류가 발생합니다(벡터는 `mv`/`dot`, 3차원 이상은 `bmm`/`matmul` 사용).

```python
mat1 = torch.randn(2, 3)
mat2 = torch.randn(3, 3)
torch.mm(mat1, mat2).shape      # (2, 3)
```

`mm`은 shape 계약이 엄격하기 때문에, 의도치 않은 차원 방송으로 인한 버그를 **컴파일 타임에 잡아주는** 효과가 있습니다. 성능이 아니라 **정확성 보증**이 `mm`을 선택하는 주된 이유입니다.

### 3.2 `torch.bmm` — 배치 행렬곱 (방송 없음)

`bmm(batch1, batch2)`는 **3차원 × 3차원** 입력에 대해 각 batch를 독립적으로 행렬곱합니다. batch 크기는 **명시적으로 동일해야 하며**, 방송을 지원하지 않습니다.

```python
A = torch.randn(10, 3, 4)       # (b, n, m)
B = torch.randn(10, 4, 5)       # (b, m, p)
torch.bmm(A, B).shape           # (10, 3, 5)
```

attention의 `Q @ Kᵀ`처럼 batch와 head 차원이 명확히 정렬된 경우에 `bmm`이 자연스럽습니다. 다만 batch 차원이 하나라도 다르면 방송이 안 되므로, 그런 경우에는 `matmul`을 사용해야 합니다.

### 3.3 `torch.mv` / `torch.dot`

- **`torch.mv(mat, vec)`**: `(n × m) @ (m,) → (n,)`
- **`torch.dot(a, b)`**: 1차원 벡터 간 내적 → 스칼라. `matmul`의 1D×1D 분기가 내부적으로 `dot`을 호출합니다.

### 3.4 `addmm` / `baddbmm` — bias 융합

`torch.addmm(bias, A, B)`는 `bias + A @ B`를 **하나의 커널**로 계산합니다. `baddbmm`은 이를 batched 버전으로 확장합니다. `nn.Linear`의 `y = xWᵀ + b`도 내부적으로 `addmm`/`mm` + bias로 분해됩니다. bias를 미리 더해두는 것보다 **융합 연산이 메모리 왕복을 줄여** 빠릅니다.

---

## 4. 방송(Broadcasting) 규칙 상세

`matmul`의 방송은 **batch 차원에만** 적용되며, 마지막 2차원(행렬 차원)은 방송되지 않습니다.

**방송 규칙**: 두 batch shape을 오른쪽에서 왼쪽으로 비교하여, 각 차원이 **같거나 둘 중 하나가 1**이면 방송됩니다.

```python
# batch (8, 1, 4)과 (8, 4) 비교
# 오른쪽부터: 4 vs 4 (일치), 1 vs 8 (1이므로 방송), 8 vs (없음 → 1로 간주) → (8, 8, 4)
A = torch.randn(8, 1, 4, 16, 64)  # batch=(8,1,4)
B = torch.randn(8, 4, 64, 32)     # batch=(8,4)
(A @ B).shape                      # (8, 8, 4, 16, 32)
```

**방송이 실패하는 경우**: batch 차원이 서로 다르면서 어느 쪽도 1이 아니면 오류가 발생합니다. 이때는 명시적으로 `.expand()`하거나 `mm`/`bmm`으로 batch를 직접 맞춰야 합니다.

> **주의**: `matmul`의 방송은 **view를 반환**하는 경우가 있어, 결과를 in-place로 수정하면 원본에 영향을 줄 수 있습니다. 결과를 수정할 계획이라면 `.clone()` 또는 `.contiguous()`를 고려하세요.

---

## 5. 성능·메모리 고려사항

### 5.1 연속성(contiguity)과 stride

행렬곱 커널은 **메모리 접근 패턴**에 민감합니다. 비연속(non-contiguous) 텐서, 특히 transpose나 slice로 생성된 텐서를 `bmm`/`matmul`에 넘기면 성능이 크게 저하될 수 있습니다. 실제로 size-1 batch 차원의 non-contiguous stride 때문에 `matmul`이 `mm`으로 folding되지 못해 **54배 느려지는** 사례도 보고되어 있습니다.

```python
# 비연속 텐서를 명시적으로 연속화
A = A.contiguous()
B = B.contiguous()
```

다만 `.contiguous()` 자체가 메모리 복사 비용을 발생시키므로, **연산이 여러 번 재사용되는 경우**에만 적용하는 것이 좋습니다.

### 5.2 `mm` vs `matmul` 성능

일반적으로 `matmul`은 입력 차원을 보고 내부적으로 `mm`/`bmm`/`mv`/`dot`으로 분기하므로, **2D×2D에서는 `mm`과 성능이 동일**합니다. `matmul`이 느린 경우는 대부분 **불필요한 방송이나 non-contiguous 텐서** 때문이지, `matmul` 자체의 오버헤드가 아닙니다.

### 5.3 정밀도와 TF32

`torch.backends.cuda.matmul.allow_tf32`는 fp32 matmul에 **TF32**를 사용할지 제어합니다. TF32는 tensor core에서 fp32보다 빠르지만 정밀도가 낮으므로, 학습 안정성이 중요한 경우 명시적으로 끄는 것을 고려해야 합니다. bf16 입력의 경우 tensor core 내부 **누적은 fp32**로 이루어지지만, 수동 루프 누적 시에는 누적 dtype을 직접 관리해야 합니다.

### 5.4 `einsum`과의 관계

`torch.einsum`은 임의의 텐서 수축(tensor contraction)을 표현할 수 있지만, 내부적으로는 **여러 `mm`/`bmm`과 방송/규약 연산으로 분해**됩니다. 가독성이 중요한 불규칙한 곱에서는 `einsum`이 유용하지만, 성능이 중요한 핫 루프에서는 명시적인 `matmul`/`mm`이 더 예측 가능합니다.

---

## 6. 실전 선택 가이드

| 상황 | 권장 연산 | 이유 |
|---|---|---|
| 차원이 다양한 범용 코드 | `matmul` / `@` | 자동 분기 + 방송 |
| 순수 2D 행렬곱, shape 검증 필요 | `mm` | 엄격한 2D 계약으로 버그 조기 발견 |
| batch × batch attention | `bmm` | batch 정렬이 명시적, 방송 오버헤드 없음 |
| 행렬 × 벡터 | `mv` | 의도 명확, `matmul`의 2D×1D 분기와 동일 |
| `bias + A@B` | `addmm` / `baddbmm` | 커널 융합으로 메모리 절약 |
| `nn.Linear` 구현 | `F.linear` | `x @ W.T + b`를 안전하게 처리 |

**`F.linear`의 전치 함정**: `nn.Linear(in, out)`의 weight shape는 `[out, in]`이며, `F.linear(x, W)`는 내부적으로 `x @ W.T`를 계산합니다. 가중치를 수동으로 자를 때는 이 전치 의미를 혼동하지 않아야 합니다.

---

## 7. Autograd와의 연결

앞서 다룬 Autograd 관점에서, 이들 연산은 모두 **미분 가능**하며 역전파 시 다음과 같은 규칙을 따릅니다:

- `C = A @ B`이면, `∂L/∂A = (∂L/∂C) @ Bᵀ`, `∂L/∂B = Aᵀ @ (∂L/∂C)`
- batch 차원이 있는 `matmul`/`bmm`에서도 동일한 규칙이 **batch별로 독립 적용**됩니다
- `matmul`의 방송은 역전파 시 **broadcast된 차원을 따라 그래디언트를 sum**하여 원래 shape으로 복원합니다

이는 이전 가이드에서 설명한 "체인 룰의 자동 적용"이 행렬 연산에서도 일관되게 동작함을 의미합니다. 다만 방송으로 인해 그래디언트가 **암묵적으로 합산**된다는 점을 기억해야 하며, 의도하지 않은 방송은 그래디언트 shape을 예상과 다르게 만들 수 있습니다.

---

**요약**: `matmul`은 "마지막 2차원은 행렬, 앞은 방송되는 batch"라는 하나의 규칙으로 모든 차원을 처리하는 **범용 연산자**이고, `mm`/`bmm`/`mv`/`dot`은 차원 계약을 **엄격히 고정**하여 정확성과 명시성을 확보하는 **전용 연산자**입니다. 성능 차이보다는 **shape 계약의 엄격함**이 선택의 주된 기준이며, non-contiguous 텐서와 불필요한 방송이 실제 성능 저하의 주범입니다.
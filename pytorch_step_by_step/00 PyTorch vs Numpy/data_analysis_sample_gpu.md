# PyTorch API 학습 문서
## — 첨부 코드 기반 종합 정리 —

이 문서는 첨부된 통합 예제 코드(데이터셋 구성 → 모델 정의 → 학습 → 평가 → 시각화)에 등장하는 **모든 PyTorch API**를 초보 학습자 눈높이에서 정리합니다. 각 API는 "무엇을 하는가 / 왜 쓰는가 / 코드에서 어떻게 쓰이는가" 순으로 설명합니다.

---

## 1. 장치(Device) 관리 — CPU vs GPU

### 1.1 `torch.cuda.is_available()`
GPU(CUDA)가 현재 환경에서 사용 가능한지 **불리언**으로 반환합니다. 드라이버·CUDA 버전·GPU 유무를 종합 판단합니다.

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

### 1.2 `torch.device()`
연산이 수행될 **장치를 추상화한 객체**입니다. `'cuda'`, `'cuda:0'`, `'cpu'`, `'mps'`(Apple Silicon) 등을 인자로 받습니다.

### 1.3 `torch.cuda.get_device_name(0)`
0번 GPU의 이름을 문자열로 반환합니다. 로그·디버깅용.

### 1.4 `.to(device)` — 텐서/모델의 장치 이동
텐서와 모델 모두에 사용 가능하며, **새 객체를 반환**(in-place 아님)합니다.

```python
model = nn.Sequential(...).to(device)     # 모델 파라미터 전체를 장치로 이동
X_batch = X_batch.to(device)              # 배치 텐서를 장치로 이동
```

> ⚠️ **핵심 규칙**: 연산에 참여하는 **모든 텐서가 같은 장치**에 있어야 합니다. 모델과 입력이 다른 장치에 있으면 `RuntimeError`가 발생합니다.
>
> ⚠️ **순서 주의**: `.to(device)`는 **optimizer 생성 전에** 호출해야 합니다. `optim.XXX(model.parameters())`가 참조를 잡은 뒤 모델을 옮기면 optimizer가 옛 파라미터를 가리킬 수 있습니다.

---

## 2. 재현성(Reproducibility) — 시드 고정

### 2.1 `torch.manual_seed(seed)`
PyTorch의 **난수 생성기(RNG) 시드**를 고정합니다. 이후의 `randn`, `rand`, 모델 초기화 등이 결정적(deterministic)이 됩니다.

```python
class SimpleDataset(Dataset):
    def __init__(self, seed=0):
        torch.manual_seed(seed)       # 데이터셋 생성 시드
        self.X = torch.randn(200, 2)
        ...

torch.manual_seed(42)                 # 모델 초기화 시드
model = nn.Sequential(...)
```

> 💡 **두 번 호출하는 이유**: 데이터 생성과 모델 초기화는 **서로 다른 시드**를 쓰는 것이 일반적입니다. 코드에서 `seed=0`(데이터)과 `42`(모델)를 분리한 것은 의도적입니다.
>
> 💡 **GPU까지 완전 재현**하려면 추가로 `torch.cuda.manual_seed_all(seed)`와 `torch.backends.cudnn.deterministic = True`가 필요합니다. 코드에서는 다루지 않았지만 실무에서는 자주 씁니다.

---

## 3. 텐서 생성과 타입 변환

### 3.1 `torch.randn(*size)`
표준정규분포 N(0,1)에서 샘플링한 텐서를 생성합니다.

```python
self.X = torch.randn(200, 2)          # (200, 2) 정규분포 입력
```

### 3.2 `torch.tensor(data, dtype=..., device=...)`
Python 리스트/NumPy 배열로부터 텐서를 생성합니다. `dtype`과 `device`를 명시적으로 지정할 수 있습니다.

```python
grid = torch.tensor(np.c_[xx.ravel(), yy.ravel()],
                    dtype=torch.float32, device=device)
```

> 💡 `torch.tensor`는 **데이터를 복사**합니다. NumPy와 메모리를 공유하려면 `torch.from_numpy()`를 사용합니다.

### 3.3 타입 캐스팅: `.long()`, `.float()`
- `.long()` → `torch.int64`. **분류 레이블·인덱스**에 사용
- `.float()` → `torch.float32`. **손실 함수 입력**에 사용

```python
self.y = (self.X[:, 0] + self.X[:, 1] > 0).long()   # 불리언 → int64 레이블
loss = criterion(outputs, y_batch.float())          # BCELoss는 float 타겟 요구
```

> ⚠️ **매우 흔한 오류**: `nn.CrossEntropyLoss`는 `.long()` 타겟을, `nn.BCELoss`는 `.float()` 타겟을 요구합니다. 잘못된 dtype은 `RuntimeError: expected scalar type ...`을 유발합니다.

### 3.4 `.item()`
0차원(스칼라) 텐서에서 **Python 숫자**를 추출합니다. 로그·집계에 사용.

```python
acc = (preds == y).float().mean().item()    # Tensor → Python float
```

> ⚠️ `.item()`은 **GPU→CPU 동기화**를 유발하므로, 학습 루프 내부에서 자주 호출하면 성능이 저하됩니다. 에포크 단위 집계에만 쓰는 것이 좋습니다.

### 3.5 `.numpy()` / `.cpu()`
- `.numpy()` → NumPy 배열로 변환. **CPU 텐서에서만** 동작
- `.cpu()` → GPU 텐서를 CPU로 이동

```python
zz = model(grid).squeeze(1).cpu().numpy().reshape(xx.shape)
```

> ⚠️ **순서**: GPU 텐서는 `.cpu()` 후에만 `.numpy()`가 가능합니다. `requires_grad=True`인 텐서는 `.detach()`도 필요합니다(→ `.detach().cpu().numpy()`).

### 3.6 `.squeeze(dim)` / `.unsqueeze(dim)`
- `.squeeze(1)` → 크기가 1인 **1번 축을 제거**
- `.unsqueeze(0)` → 지정 위치에 크기 1인 축을 **추가**

```python
outputs = model(X_batch).squeeze(1)    # (16, 1) → (16,)
```

> 💡 모델이 `(batch, 1)`을 출력하고 타겟이 `(batch,)`이면, `.squeeze(1)`로 축을 맞춰야 손실 함수가 shape 오류를 내지 않습니다. 이 코드의 `nn.Linear(4, 1)` + `Sigmoid` 조합에서 특히 중요합니다.

---

## 4. 데이터 로딩 — `Dataset`과 `DataLoader`

### 4.1 `torch.utils.data.Dataset` (추상 클래스)

커스텀 데이터셋의 **표준 인터페이스**입니다. 두 메서드를 반드시 구현해야 합니다.

| 메서드 | 역할 | 코드 |
|---|---|---|
| `__len__(self)` | 전체 샘플 수 반환 | `return len(self.X)` |
| `__getitem__(self, idx)` | idx번째 샘플 반환 | `return self.X[idx], self.y[idx]` |

```python
class SimpleDataset(Dataset):
    def __init__(self, seed=0): ...
    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]
```

> 💡 `Dataset`은 **"샘플 하나를 꺼내는 방법"** 만 정의합니다. 배치화·셔플·병렬 로딩은 `DataLoader`가 담당합니다.

### 4.2 `torch.utils.data.DataLoader`

`Dataset`을 **배치 단위로 순회 가능한 이터레이터**로 감쌉니다.

```python
loader = DataLoader(dataset, batch_size=16, shuffle=True)
for X_batch, y_batch in loader:      # (16, 2), (16,) 씩 꺼내짐
    ...
```

주요 인자:

| 인자 | 의미 |
|---|---|
| `batch_size` | 배치당 샘플 수. 코드에서는 16 |
| `shuffle=True` | 에포크마다 **순서를 무작위로 섞음**. 학습 시 필수 |
| `num_workers` | 병렬 로딩 프로세스 수(코드에선 미사용, 기본 0) |
| `drop_last` | 마지막 배치가 batch_size보다 작으면 버림 |

> ⚠️ **`shuffle=True`의 의미**: 같은 데이터를 여러 에포크 반복할 때 **배치 조합을 매번 다르게** 만들어 과적합을 완화합니다. 검증/테스트 로더에서는 `shuffle=False`가 일반적입니다.

---

## 5. 모델 정의 — `torch.nn`

### 5.1 `nn.Sequential`
모듈을 **순차적으로 연결**한 컨테이너입니다. `forward`는 각 모듈을 순서대로 통과시킵니다.

```python
model = nn.Sequential(
    nn.Linear(2, 4),
    nn.ReLU(),
    nn.Linear(4, 1),
    nn.Sigmoid()
).to(device)
```

> 💡 간단한 피드포워드 모델에 편리합니다. 복잡한 분기·스킵 연결이 필요하면 `nn.Module`을 상속해 `forward`를 직접 정의해야 합니다.

### 5.2 `nn.Linear(in_features, out_features)`
완전 연결층. 내부적으로 `y = x @ W.T + b`를 계산합니다. `W`의 shape은 `(out, in)`, `b`는 `(out,)`이며 **자동으로 `requires_grad=True`** 로 초기화됩니다.

```python
nn.Linear(2, 4)    # 입력 2차원 → 출력 4차원
nn.Linear(4, 1)    # 입력 4차원 → 출력 1차원
```

> ⚠️ **전치 함정**: weight shape이 `[out, in]`이므로 수동 계산 시 `x @ W.T + b`임을 기억해야 합니다.

### 5.3 `nn.ReLU()`
`max(0, x)` — **비선형성**을 부여하는 활성화 함수. 은닉층 사이에 배치합니다.

### 5.4 `nn.Sigmoid()`
`1 / (1 + exp(-x))` — 출력을 **(0, 1) 확률**로 압축합니다. 이진 분류의 최종 출력에 사용합니다.

> ⚠️ **`BCELoss`와 `Sigmoid`의 관계**: `BCELoss`는 **확률(0~1) 입력**을 가정하므로 `Sigmoid` 출력을 그대로 받습니다. `BCEWithLogitsLoss`를 쓰면 `Sigmoid`를 내부에서 처리하므로 모델에서 `Sigmoid`를 빼야 합니다. **둘 중 하나만** 써야 합니다.

---

## 6. 손실 함수 — `nn.BCELoss`

### 6.1 `nn.BCELoss()`
**Binary Cross Entropy** — 이진 분류의 표준 손실 함수입니다.

$$\text{BCE}(p, y) = -[y \log p + (1-y)\log(1-p)]$$

```python
criterion = nn.BCELoss()
loss = criterion(outputs, y_batch.float())    # 둘 다 (batch,) float
```

> ⚠️ **요구 조건**:
> - 입력 `outputs`는 **이미 Sigmoid를 통과한 확률** (0~1)
> - 타겟 `y_batch`는 **float 타입**. 코드에서 `.float()`를 호출하는 이유
> - 둘의 **shape이 동일**해야 함 → `.squeeze(1)`로 축 맞춤

---

## 7. 최적화 — `torch.optim.SGD`

### 7.1 `optim.SGD(model.parameters(), lr=0.1)`
**확률적 경사하강법** 옵티마이저. `model.parameters()`로 학습 대상 파라미터를 등록합니다.

| 인자 | 의미 |
|---|---|
| `model.parameters()` | 학습할 파라미터 제너레이터. **모델 `.to(device)` 후** 호출 |
| `lr` | 학습률. 코드에서는 0.1 |

> 💡 `model.parameters()`는 **제너레이터**이므로 한 번 소비하면 재사용이 안 됩니다. 옵티마이저 생성 시 한 번만 넘기면 됩니다.

### 7.2 `optimizer.zero_grad()`
등록된 모든 파라미터의 `.grad`를 **0으로 초기화**합니다.

```python
optimizer.zero_grad()   # ← 반드시 loss.backward() 전에!
```

> ⚠️ **왜 필요한가**: PyTorch의 `.grad`는 **누적**됩니다. 초기화하지 않으면 이전 배치의 그래디언트가 더해져 학습이 잘못됩니다. 이전 Autograd 가이드에서 강조한 "그래디언트 누적" 특성의 실전 적용입니다.

### 7.3 `optimizer.step()`
`.grad`를 이용해 **파라미터를 업데이트**합니다. SGD의 경우 `p ← p - lr * p.grad`.

### 7.4 학습 루프의 5단계 (표준 패턴)

```python
optimizer.zero_grad()                          # 1) 기울기 초기화
outputs = model(X_batch).squeeze(1)            # 2) 순전파
loss = criterion(outputs, y_batch.float())     # 3) 손실 계산
loss.backward()                                # 4) 기울기 계산
optimizer.step()                               # 5) 파라미터 업데이트
```

> 💡 이 **5줄 패턴**은 PyTorch 학습 루프의 심장입니다. 순서를 외우지 말고 각 줄의 역할을 이해하는 것이 중요합니다.

---

## 8. 학습/평가 모드 — `train()` / `eval()`

### 8.1 `model.train()` / `model.eval()`
모델의 **모드 플래그**를 전환합니다. `Dropout`과 `BatchNorm`의 동작이 달라집니다.

| 모드 | Dropout | BatchNorm |
|---|---|---|
| `train()` | 활성(랜덤 드롭) | 배치 통계 사용 |
| `eval()` | 비활성 | 이동 평균 통계 사용 |

```python
def evaluate_accuracy(model, X, y):
    model.eval()                    # 평가 모드 진입
    with torch.no_grad():
        ...
    model.train()                   # 원래 학습 모드로 복원
    return acc
```

> ⚠️ **이 코드에서 `train()`/`eval()`이 중요한 이유**: 지금은 Dropout/BatchNorm이 없어 결과 차이가 없지만, **모델에 이들 층이 추가되는 순간** `eval()` 누락은 검증 정확도의 심각한 왜곡을 초래합니다. 처음부터 습관을 들이는 것이 좋습니다.
>
> ⚠️ **복원 습관**: `eval()`로 전환 후 반드시 `train()`으로 되돌려야 합니다. 헬퍼 함수가 스스로 복원하는 패턴이 안전합니다.

---

## 9. 그래디언트 비활성화 — `torch.no_grad()`

### 9.1 `with torch.no_grad():`
블록 내부에서 **계산 그래프를 생성하지 않습니다**. 추론·평가 시 메모리와 시간을 절약합니다.

```python
with torch.no_grad():
    preds = (model(X).squeeze(1) > 0.5).long()
```

> 💡 **평가에 반드시 필요한 이유**: 추론 시에는 역전파가 필요 없는데, 그래프를 만들면 **중간 활성화가 메모리에 남아** OOM을 유발하거나 느려집니다. 이전 가이드의 `no_grad`/`inference_mode` 설명과 일맥상통합니다.
>
> 💡 **코드에서 세 번 사용**: `evaluate_accuracy` 내부, 최종 평가, 결정 경계 계산. **모든 추론 지점에 빠짐없이** 적용된 좋은 예입니다.

---

## 10. 상태 관리 — `state_dict`와 `deepcopy`

### 10.1 `model.state_dict()`
모델의 **모든 파라미터와 버퍼를 이름→텐서 딕셔너리**로 반환합니다. 저장·복원·전이 학습의 표준 수단입니다.

```python
best_state = copy.deepcopy(model.state_dict())
```

> ⚠️ **`deepcopy`가 필요한 이유**: `state_dict()`는 텐서를 **참조**로 담습니다. 이후 `optimizer.step()`이 파라미터를 in-place로 갱신하면 `state_dict`의 값도 함께 바뀝니다. `deepcopy`로 **스냅샷**을 떠야 "최적 시점"의 파라미터가 보존됩니다. 이는 이전 Autograd 가이드에서 다룬 in-place 연산 주의사항과 연결됩니다.

### 10.2 `model.load_state_dict(state)`
딕셔너리의 파라미터를 모델에 **덮어씁니다**.

```python
model.load_state_dict(best_state)
```

> 💡 이 코드의 패턴은 **early stopping의 기초**입니다. "가장 손실이 낮았던 에포크의 파라미터로 되돌리기" — 실무에서는 patience를 두고 더 정교하게 구현합니다.

---

## 11. 텐서 연산자 (코드에 등장하는 것)

### 11.1 비교 연산 → 불리언 텐서
```python
(self.X[:, 0] + self.X[:, 1] > 0)     # 불리언 텐서
(model(X).squeeze(1) > 0.5)           # 임계값 비교
```

### 11.2 인덱싱: `X[:, 0]`, `X[:, 1]`
- `X[:, 0]` → 모든 행의 0번 열 (첫 번째 특성)
- `X[:, 1]` → 모든 행의 1번 열

### 11.3 불리언 인덱싱
```python
probs_np[y_np == 0]     # 클래스 0인 샘플의 확률만 추출
```

### 11.4 브로드캐스팅 덧셈
```python
self.X[:, 0] + self.X[:, 1]     # 두 1D 텐서 원소별 합
```

### 11.5 `.mean()`
텐서 전체의 평균을 스칼라 텐서로 반환합니다.

```python
acc = (preds == y).float().mean().item()
```

> 💡 `(preds == y)`는 불리언 텐서 → `.float()`로 0/1 변환 → `.mean()`으로 정확도 계산. **정확도 계산의 표준 관용구**입니다.

### 11.6 `.reshape(shape)`
텐서의 shape을 변경합니다(비연속이면 복사). NumPy의 `reshape`과 동일합니다.

```python
zz = model(grid).squeeze(1).cpu().numpy().reshape(xx.shape)
```

---

## 12. 코드에서 주의 깊게 봐야 할 패턴

### 12.1 `X_all` / `y_all` 사전 이동
```python
X_all = dataset.X.to(device)
y_all = dataset.y.to(device)
```
전체 데이터를 **한 번만** 장치로 옮겨 평가 시 재사용합니다. 배치 루프에서 매번 `.to(device)`하는 것과 대조적입니다.

### 12.2 `evaluate_accuracy` 헬퍼의 모드 관리
```python
def evaluate_accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        ...
    model.train()      # ← 복원을 잊지 않음
    return acc
```
**모드 진입 → 작업 → 복원**의 3단 구조가 안전한 패턴입니다.

### 12.3 `avg_loss = epoch_loss / len(loader)`
배치 손실의 **평균의 평균**입니다. 배치 크기가 균일하므로 유효하지만, 마지막 배치가 작으면 약간의 편향이 생깁니다(엄밀히는 샘플 수 가중 평균이 정확).

### 12.4 GPU→NumPy 변환 순서
```python
model(grid).squeeze(1).cpu().numpy()   # CPU 이동 후 NumPy
```
GPU 텐서는 `.cpu()` 없이 `.numpy()` 불가. **`.detach()`는 `no_grad` 안이므로 생략 가능**하지만, `no_grad` 밖이라면 `.detach()`가 필수입니다.

---

## 13. 자주 발생하는 오류 & 해결

| 오류 메시지 | 원인 | 해결 |
|---|---|---|
| `RuntimeError: expected scalar type Float but found Long` | `BCELoss`에 `.long()` 타겟 전달 | `y_batch.float()` |
| `RuntimeError: expected scalar type Long but found Float` | `CrossEntropyLoss`에 `.float()` 타겟 전달 | `y_batch.long()` |
| `RuntimeError: mat1 and mat2 shapes cannot be multiplied` | `Linear` 입출력 차원 불일치 | `in_features` 확인 |
| `RuntimeError: Expected all tensors to be on the same device` | 모델/입력 장치 불일치 | `.to(device)` 일관 적용 |
| `RuntimeError: element 0 of tensors does not require grad` | `no_grad` 내부에서 `backward()` | `no_grad` 블록 밖으로 |
| 학습이 안 됨 / 손실 진동 | `zero_grad()` 누락 | 매 배치 시작 시 호출 |
| 검증 정확도가 학습과 크게 다름 | `eval()` 누락 (Dropout/BN) | 평가 전 `model.eval()` |

---

## 14. API 빠른 참조표

| 분류 | API | 한 줄 요약 |
|---|---|---|
| 장치 | `torch.device()` | 연산 장치 추상화 |
| 장치 | `torch.cuda.is_available()` | GPU 사용 가능 여부 |
| 장치 | `.to(device)` | 텐서/모델을 장치로 이동 |
| 재현성 | `torch.manual_seed(seed)` | RNG 시드 고정 |
| 생성 | `torch.randn(*size)` | 표준정규분포 샘플 |
| 생성 | `torch.tensor(data, dtype, device)` | 데이터로부터 텐서 생성 |
| 타입 | `.long()` / `.float()` | int64 / float32 캐스팅 |
| 타입 | `.item()` | 스칼라 텐서 → Python 숫자 |
| 변환 | `.cpu()` / `.numpy()` | CPU 이동 / NumPy 변환 |
| shape | `.squeeze(dim)` / `.unsqueeze(dim)` | 크기 1 축 제거/추가 |
| shape | `.reshape(shape)` | shape 변경 |
| 데이터 | `Dataset` | `__len__`, `__getitem__` 구현 |
| 데이터 | `DataLoader` | 배치화·셔플·순회 |
| 모델 | `nn.Sequential` | 모듈 순차 연결 |
| 모델 | `nn.Linear(in, out)` | 완전 연결층 |
| 모델 | `nn.ReLU()` | 비선형 활성화 |
| 모델 | `nn.Sigmoid()` | (0,1) 확률 출력 |
| 손실 | `nn.BCELoss()` | 이진 교차 엔트로피 |
| 최적화 | `optim.SGD(params, lr)` | 확률적 경사하강법 |
| 최적화 | `optimizer.zero_grad()` | 기울기 초기화 |
| 최적화 | `optimizer.step()` | 파라미터 업데이트 |
| 학습 | `loss.backward()` | 역전파로 기울기 계산 |
| 모드 | `model.train()` / `model.eval()` | 학습/평가 모드 전환 |
| 모드 | `torch.no_grad()` | 계산 그래프 비활성화 |
| 상태 | `model.state_dict()` | 파라미터 딕셔너리 |
| 상태 | `model.load_state_dict(state)` | 파라미터 덮어쓰기 |
| 집계 | `.mean()` | 평균 |
| 집계 | `(preds == y).float().mean()` | 정확도 관용구 |

---

## 15. 학습 로드맵 (이 코드를 마스터했다면)

이 코드는 PyTorch 학습의 **가장 중요한 90%** 를 담고 있습니다. 다음 단계로 나아가려면:

1. **`nn.Module` 서브클래싱** — `Sequential`의 한계를 넘어 커스텀 `forward` 정의
2. **검증 데이터셋 분리** — `train_test_split`, 검증 로더 추가
3. **다양한 손실/최적화** — `CrossEntropyLoss`, `Adam`, learning rate scheduler
4. **정규화** — `Dropout`, `BatchNorm1d`, weight decay
5. **early stopping 본격 구현** — patience, `best_state` 복원 자동화
6. **`torch.save` / `torch.load`** — 모델·옵티마이저 상태 저장/복원
7. **DataLoader 고급** — `num_workers`, `pin_memory`, 커스텀 `collate_fn`

---

**핵심 요약**: 이 코드는 **(1) 장치 일관성, (2) 재현성, (3) 표준 학습 5단계, (4) 모드 전환과 `no_grad`, (5) 상태 스냅샷** 이라는 5가지 축을 모두 갖춘 모범적인 학습 루프입니다. 각 API를 개별적으로 외우기보다 **"왜 이 위치에 이 API가 있는가"** 를 이해하는 것이 학습의 핵심입니다.
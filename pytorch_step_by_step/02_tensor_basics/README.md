# 2단계: 텐서 기초와 연산 (`02_tensor_basics`)

> **English version:** [README.en.md](README.en.md)  
> 원본 폴더: [`torch_lab/02_tensor_basics/`](../../02_tensor_basics/)

PyTorch의 핵심 자료구조인 **텐서(Tensor)**의 생성, 차원(0D~4D), 자료형(`dtype`), 브로드캐스팅, 인덱싱/마스킹, 차원 변환, NumPy/GPU 연동, 행렬 곱셈(`matmul` vs `mm`/`bmm`/`mv`/`dot`)을 독립 실행 가능한 스크립트로 익힙니다.

## 실습 순서

| 순서 | 파일명 | 핵심 개념 | 원본 매핑 |
|---|---|---|---|
| 1 | `01_tensor_creation_and_dims.py` | 텐서 생성 함수, 0D~4D 실전 의미 | 01, 02 (import 누락 수정) |
| 2 | `02_dtypes_and_arithmetic.py` | 자료형 변환, 원소별·스칼라 연산 | 03, 04 |
| 3 | `03_broadcasting.py` | 브로드캐스팅 규칙과 실패 사례 | 05, 21 |
| 4 | `04_indexing_slicing_masking.py` | 인덱싱, 슬라이싱, 불리언 마스크 | 06, 07, 08, 09 (NameError 수정), 22 |
| 5 | `05_reshape_cat_stack_permute.py` | `cat`/`stack`/`split`/`permute`/`squeeze` | 10 (import 누락 수정), 23 |
| 6 | `06_numpy_and_device_interop.py` | NumPy 메모리 공유, `.detach().cpu().numpy()` | 11~18 (NameError/import 수정) |
| 7 | `07_challenge_matmul_and_race.py` | `dot`/`mv`/`mm`/`bmm`/`matmul` & CPU vs GPU | 20, 21, 24 |

실행 예시:

```powershell
uv run --no-sync python torch_lab/pytorch_step_by_step/02_tensor_basics/01_tensor_creation_and_dims.py
```

## 심화 참고 문서
- Autograd 가이드: [한국어](PyTorch_Autograd.md) | [English](PyTorch_Autograd.en.md)
- MatMul 연산자 가이드: [한국어](PyTorch_MatMul.md) | [English](PyTorch_MatMul.en.md)

## 핵심 주의사항
1. **메모리 공유**: `torch.from_numpy(arr)`는 CPU에서 NumPy 배열과 메모리를 공유합니다. 독립 복사본이 필요하면 `torch.tensor(arr)`를 사용하세요.
2. **GPU 텐서 → NumPy**: `gpu_tensor.numpy()`는 에러가 발생합니다. 항상 `.detach().cpu().numpy()`를 사용하세요.
3. **`reshape` vs `view`**: `transpose()` 이후 텐서는 메모리상 비연속(non-contiguous)이므로 `.view()`가 실패할 수 있습니다. `.reshape()` 또는 `.contiguous().view()`를 사용하세요.
4. **`torch.cat` vs `torch.stack`**: `cat`은 기존 차원을 따라 이어 붙이고(차원 수 유지), `stack`은 새로운 차원을 추가해 쌓습니다(차원 수 +1).

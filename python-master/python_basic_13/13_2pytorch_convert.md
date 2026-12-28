`13_2_pytorch.py`로 수정했습니다. 원본의 CODE 13-1~13-15 구조는 유지하고, 개념과 이유를 설명하는 영문 주석을 넣었습니다.

| 원본 (scikit-learn, NumPy) | 수정본 (PyTorch) |
|---|---|
| `datasets.load_iris()` | 150개 데이터를 코드에 직접 포함 |
| `train_test_split` | `torch.randperm`을 사용한 함수 |
| `KNeighborsClassifier` | `torch.cdist`, `topk`, 투표 방식으로 직접 구현 |
| `np.array` | `torch.tensor` |

**실행 결과**
- 훈련 정확도는 0.964, 테스트 정확도는 0.974입니다.
- 새 샘플 `[6, 3.5, 5, 1.5]`는 `versicolor`로 예측됩니다.
- 데이터와 라벨은 scikit-learn의 Iris와 일치합니다. 같은 훈련/테스트 분할을 주면 테스트 예측값도 scikit-learn k-NN과 똑같이 나옵니다.

**원본과 다른 점**
- **데이터 분할:** `random_state=0`을 써도 PyTorch와 scikit-learn은 섞는 순서가 다릅니다. 그래서 예측 배열과 정확도가 교재의 값과 다를 수 있습니다.
- **데이터셋 항목:** `iris`에는 코드에서 쓰는 4개 키만 넣었고, `DESCR` 같은 부가 정보는 뺐습니다.
- **원본의 오류:** CODE 13-8의 `iris['target'],\2`에서 `2`는 문법 오류(SyntaxError)를 일으킵니다. 원본을 그대로 쓰실 경우 `\2`를 지워 주세요.

---

와인 분류 코드도 같은 방식으로, 영문 주석을 넣은 PyTorch 버전으로 바꾸고 실행해 확인하겠습니다.

`13_2_lab_1_wine_pytorch.py`로 수정했습니다. 이전과 동일하게 PyTorch만 사용하고 영문 주석을 넣었으며, 178개 와인 데이터는 코드에 직접 포함했습니다.

실행 결과는 **훈련 정확도 0.865, 테스트 정확도 0.622**입니다. 데이터는 scikit-learn의 Wine과 일치하고, 같은 분할에서는 예측값도 scikit-learn k-NN과 똑같습니다. 다만 PyTorch는 데이터를 섞는 순서가 달라서, 원본 코드(`random_state=0`)의 정확도와는 다를 수 있습니다.

정확도가 낮은 주된 이유는 특성마다 값의 크기가 크게 다르기 때문입니다. `proline`처럼 값이 큰 특성이 거리 계산을 좌우합니다. 아래처럼 표준화하는 코드를 `train_test_split` 다음에 넣으면, 같은 분할에서 **훈련 0.977, 테스트 0.978**로 올라갑니다.

```python
# Standardize each feature using statistics from the training set only
mean, std = X_train.mean(dim=0), X_train.std(dim=0, unbiased=False)
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std
```

원본과 동일한 흐름을 유지하려고 파일에는 넣지 않았습니다. 학습용으로는 넣기 전과 후의 정확도를 비교해 보시면 전처리의 효과를 잘 알 수 있습니다.
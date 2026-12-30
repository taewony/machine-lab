# NumPy vs PyTorch 최종 점검 퀴즈 (Final Review Quiz)

복합 문제 4개 · 정답코드는 문서 뒷부분에 정리 (배포 전에 정답 부분을 분리하세요)

## 출제 범위 (Coverage)

| 개념 (Concept) | Q1 | Q2 | Q3 | Q4 |
| --- | --- | --- | --- | --- |
| Dimensions, Shape, Size, dtype | ● |  |  | ● |
| Arange, LinSpace | ● |  |  |  |
| Sorting |  | ● | ● | ● |
| Concatenate |  |  | ● | ● |
| Indexing, Slicing | ● | ● |  |  |
| Filtering Condition |  | ● |  | ● |
| Reshape, Flatten | ● |  |  | ● |
| Generate Random |  |  |  | ● |
| Math Operations | ● |  | ● | ● |
| Aggregation Function | ● | ● | ● | ● |

**공통 지시 (Instructions):** 모든 문제를 NumPy와 PyTorch 두 가지로 작성하고, 결과가 다르면 이유를 설명하세요. / Solve every problem in both NumPy and PyTorch, and explain any differences in the results.

## Quiz 1. 센서 데이터 다루기 (Handling Sensor Data)

1. 0부터 23까지의 정수를 float32 타입으로 만들고 (2, 3, 4) 형태로 바꾸세요. Create the integers 0 to 23 as float32 and reshape them to (2, 3, 4).
2. 차원 수, shape, 전체 원소 수, dtype을 출력하세요. Print the number of dimensions, shape, total number of elements, and dtype.
3. 0부터 3까지 균등한 4개의 값을 만들고 기본 dtype을 확인한 뒤, float32로 바꿔 원본에 더하세요. Create 4 evenly spaced values from 0 to 3, check the default dtype, convert to float32, and add them to the original.
4. 결과에서 두 번째 블록의 모든 행, 마지막 두 열을 추출하세요. From the result, extract all rows and the last two columns of the second block.
5. 결과를 (6, n) 형태로 바꾸고, 1차원으로 편 뒤 앞의 5개 값과 전체 합을 출력하세요. Reshape the result to (6, n), then flatten it and print the first 5 values and the total sum.

## Quiz 2. 시험 성적 분석 (Exam Score Analysis)

행은 학생, 열은 국어·영어·수학입니다. / Rows are students; columns are Korean, English, and Math.

```python
data = [[88, 92, 75],
        [45, 60, 52],
        [95, 85, 91],
        [70, 68, 81],
        [55, 79, 64]]
```

1. 2\~4번째 학생의 국어·영어 점수를 슬라이싱하고, 모든 학생의 수학 점수를 추출하세요. Slice the Korean and English scores of students 2 to 4, and extract every student’s Math score.
2. 학생별 평균을 구하세요. Compute the average score of each student.
3. 평균 70 이상이면서 국어 60 이상인 학생만 필터링하세요. Filter students with an average of at least 70 and a Korean score of at least 60.
4. 필터링한 학생을 평균 내림차순으로 정렬하세요. Sort the filtered students by average in descending order.
5. 과목별 최고점과 최고점 학생의 인덱스를 구하세요. Find the highest score per subject and the index of the student who earned it.

## Quiz 3. 두 반 합치기와 가중 점수 (Merging Classes and Weighted Scores)

```python
class_a = [[10., 20., 30.], [40., 50., 60.]]
class_b = [[15., 25., 35.], [ 5., 45., 55.]]
weights = [0.2, 0.3, 0.5]
```

1. 두 반을 행 방향으로 이어 붙이고 shape를 확인하세요. Concatenate the two classes along rows and check the shape.
2. 행렬곱으로 학생별 가중 점수를 구하세요. Compute each student’s weighted score using matrix multiplication.
3. 가중 점수가 높은 순서의 인덱스와 점수를 출력하세요. Print the indices and scores in descending order of weighted score.
4. 평균과 표준편차를 구하세요. 두 라이브러리의 기본 표준편차가 왜 다른지 설명하고 값을 일치시키세요. Compute the mean and standard deviation. Explain why the default results differ and make them match.
5. 합친 데이터의 모든 원소에 2를 곱하고 10을 빼세요. Multiply every element of the merged data by 2 and subtract 10.

## Quiz 4. 랜덤 데이터 파이프라인 (Random Data Pipeline)

1. seed를 42로 고정하고 0\~100 정수로 (4, 5) 데이터를 만든 뒤 shape, size, dtype을 출력하세요. Set the seed to 42, create (4, 5) random integers from 0 to 100, and print shape, size, and dtype.
2. 50 미만의 값은 0으로 바꾼 새 배열을 만드세요. Create a new array in which values below 50 are replaced with 0.
3. 원본에서 50 이상인 값의 개수를 구하고, 상위 3개를 내림차순으로 출력하세요. Count the values of at least 50 in the original and print the top 3 in descending order.
4. 0\~1 난수 (1, 5)를 만들어 100을 곱한 뒤 원본 아래에 이어 붙이세요. dtype은 어떻게 변하나요? Create (1, 5) random numbers in \[0, 1), multiply by 100, and append them below the original. How does the dtype change?
5. Min-Max 정규화를 한 뒤 1차원으로 펴고, (n, 1) 형태로 바꾸세요. 최솟값과 최댓값을 확인하세요. Apply min-max normalization, flatten, reshape to (n, 1), and check the minimum and maximum.

---

## 정답코드 (Answer Key)

NumPy 결과는 실행해 확인했습니다. PyTorch 코드는 작성 환경에 설치할 수 없어 실행 검증을 하지 못했으니, 수업 전에 한 번 실행해 주세요.

```python
import numpy as np
import torch
```

### 정답 1 (Answer 1)

```python
# NumPy
a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
print(a.ndim, a.shape, a.size, a.dtype)
v = np.linspace(0, 3, 4)
print(v.dtype)                       # float64
c = a + v.astype(np.float32)
print(c[1, :, -2:])
print(c.reshape(6, -1).shape)
print(c.flatten()[:5], c.sum())

# PyTorch
t = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
print(t.ndim, t.shape, t.numel(), t.dtype)
v = torch.linspace(0, 3, 4)
print(v.dtype)                       # torch.float32
d = t + v.float()
print(d[1, :, -2:])
print(d.reshape(6, -1).shape)
print(d.flatten()[:5], d.sum())
```

결과: 3차원, (2, 3, 4), 24개 / 추출값 \[\[16, 18\], \[20, 22\], \[24, 26\]\] / (6, 4) / \[0, 2, 4, 6, 4\] / 합 312

핵심: `size`(NumPy)와 `numel()`(PyTorch), linspace의 기본 dtype 차이.

### 정답 2 (Answer 2)

```python
# NumPy
s = np.array(data)
print(s[1:4, :2])
print(s[:, 2])
m = s.mean(axis=1)
mask = (m >= 70) & (s[:, 0] >= 60)
order = np.argsort(-m[mask])
print(s[mask][order])
print(s.max(axis=0), s.argmax(axis=0))

# PyTorch
s = torch.tensor(data)
print(s[1:4, :2])
print(s[:, 2])
m = s.float().mean(dim=1)            # 정수 텐서는 float 변환 필요
mask = (m >= 70) & (s[:, 0] >= 60)
order = torch.argsort(m[mask], descending=True)
print(s[mask][order])
print(s.max(dim=0).values, s.argmax(dim=0))
```

결과: 평균 \[85, 52.33, 90.33, 73, 66\] / 정렬 결과 \[\[95, 85, 91\], \[88, 92, 75\], \[70, 68, 81\]\] / 최고점 \[95, 92, 91\] / 인덱스 \[2, 0, 2\]

핵심: `axis`와 `dim`, 조건 결합에는 `&`와 괄호 사용.

### 정답 3 (Answer 3)

```python
# NumPy
X = np.concatenate([np.array(class_a), np.array(class_b)], axis=0)
sc = X @ np.array(weights)
order = np.argsort(-sc)
print(X.shape, order, sc[order])
print(sc.mean(), sc.std())           # 모표준편차 (ddof=0)
print(X * 2 - 10)

# PyTorch
X = torch.cat([torch.tensor(class_a), torch.tensor(class_b)], dim=0)
sc = X @ torch.tensor(weights)
order = torch.argsort(sc, descending=True)
print(X.shape, order, sc[order])
print(sc.mean(), sc.std(correction=0))  # 기본값은 correction=1
print(X * 2 - 10)
```

결과: (4, 3) / 순서 \[1, 3, 2, 0\] / 점수 \[53, 42, 28, 23\] / 평균 36.5 / 표준편차 약 11.80

핵심: NumPy의 `std`는 N으로, PyTorch의 `std`는 기본적으로 N-1로 나눕니다(약 13.63).

### 정답 4 (Answer 4)

```python
# NumPy
np.random.seed(42)
x = np.random.randint(0, 101, size=(4, 5))
print(x.shape, x.size, x.dtype)
y = np.where(x < 50, 0, x)
passed = x[x >= 50]
print(passed.size, np.sort(passed)[::-1][:3])
r = np.random.rand(1, 5) * 100
z = np.concatenate([x, r], axis=0)
print(z.shape, z.dtype)              # (5, 5) float64
n = (z - z.min()) / (z.max() - z.min())
out = n.flatten().reshape(-1, 1)
print(out.shape, out.min(), out.max())

# PyTorch
torch.manual_seed(42)
x = torch.randint(0, 101, (4, 5))
print(x.shape, x.numel(), x.dtype)
y = torch.where(x < 50, 0, x)
passed = x[x >= 50]
print(passed.numel(), torch.sort(passed, descending=True).values[:3])
r = torch.rand(1, 5) * 100
z = torch.cat([x, r], dim=0)
print(z.shape, z.dtype)              # torch.Size([5, 5]) torch.float32
n = (z - z.min()) / (z.max() - z.min())
out = n.flatten().reshape(-1, 1)
print(out.shape, out.min(), out.max())
```

결과: NumPy는 50 이상이 12개, 상위 3개는 \[99, 92, 87\]입니다. 같은 seed라도 두 라이브러리의 난수는 서로 다르므로 PyTorch 값은 다르게 나옵니다. 정규화 후 shape는 (25, 1), 최솟값 0, 최댓값 1입니다.

핵심: `torch.sort`는 값과 인덱스를 함께 반환합니다.

import numpy as np

# 1. 벡터(Vector)와 행렬(Matrix) 생성
v1 = np.array([1, 2, 3])
v2 = np.array([4, 5, 6])

A = np.array([[1, 2], 
              [3, 4]])
B = np.array([[5, 6], 
              [7, 8]])

print("--- 1. 벡터 내적 (Dot Product) ---")
# 두 벡터의 같은 위치 원소끼리 곱한 뒤 모두 더함 (1*4 + 2*5 + 3*6 = 32)
dot_v = np.dot(v1, v2) # 또는 v1 @ v2
print("v1 · v2 =", dot_v)


print("\n--- 2. 행렬 곱셈과 원소별 곱셈의 차이 ---")
# 원소별 곱셈 (*) : 같은 위치의 숫자끼리 단순 곱셈
print("원소별 곱셈 (A * B):\n", A * B)

# 행렬 곱셈 (@ 또는 np.matmul) : 선형대수의 진짜 행렬 곱
print("행렬 곱셈 (A @ B):\n", A @ B)


print("\n--- 3. 전치 행렬 (Transpose)과 단위 행렬 ---")
# 행과 열을 뒤바꿈
print("A의 전치 행렬 (A.T):\n", A.T)

# 대각선이 모두 1이고 나머지는 0인 단위 행렬 (곱해도 자기 자신이 나옴)
I = np.eye(2)
print("단위 행렬 (I):\n", I)


print("\n--- 4. 행렬식(Determinant)과 역행렬(Inverse) ---")
# 행렬식: 역행렬이 존재하는지 판별 (0이면 역행렬 없음)
det_A = np.linalg.det(A)
print(f"A의 행렬식: {det_A:.2f}")

# 역행렬: 원래 행렬과 곱했을 때 단위 행렬(I)이 되는 행렬
inv_A = np.linalg.inv(A)
print("A의 역행렬:\n", inv_A)
print("A @ inv_A (단위 행렬 확인):\n", np.round(A @ inv_A))


print("\n--- 5. 연립방정식 풀기 (Ax = b) ---")
# 방정식: 1x + 2y = 5, 3x + 4y = 11
b = np.array([5, 11])

# 방법 1: 역행렬 이용 (x = A^-1 * b)
x_inv = inv_A @ b

# 방법 2: np.linalg.solve 이용 (속도가 더 빠르고 수치적으로 안정적)
x_solve = np.linalg.solve(A, b)
print("방정식의 해 (x, y):", x_solve) # 출력: [1. 2.] -> x=1, y=2


print("\n--- 6. 고유값(Eigenvalue)과 고유벡터(Eigenvector) ---")
# PCA(주성분 분석) 등 차원 축소 알고리즘의 핵심 원리
eigenvalues, eigenvectors = np.linalg.eig(A)
print("고유값:", eigenvalues)
print("고유벡터:\n", eigenvectors)

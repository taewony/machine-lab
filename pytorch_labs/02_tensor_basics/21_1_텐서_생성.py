"""
학생 실습 파일
원본 노트북 셀: 39
실습 단위: 1. 텐서 생성

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
import torch
import numpy as np
import time

# 1. 텐서 생성
# torch.arange를 사용하여 1부터 5까지의 정수를 담은 텐서 a와,
# 6부터 10까지의 정수를 담은 텐서 b를 생성한다.
a = torch.arange(1, 6)  # 결과: tensor([1, 2, 3, 4, 5])
b = torch.arange(6, 11) # 결과: tensor([ 6,  7,  8,  9, 10])

# 2. 기본 연산
# 텐서 a와 b의 원소별 덧셈과 곱셈을 수행한다.
print(f"a + b = {a + b}")      # 결과: tensor([ 7,  9, 11, 13, 15])
print(f"a * b = {a * b}")      # 결과: tensor([ 6, 14, 24, 36, 50])

# 3. 브로드캐스팅
# 텐서 c는 (3,1) 형태로 생성되며, 텐서 d는 (3,) 형태이다.
# 두 텐서를 더하면, 브로드캐스팅 규칙에 따라 d가 (3,1)로 확장되어 (3,3) 형태의 결과가 생성된다.
c = torch.tensor([[1], [2], [3]])  # shape: (3,1)
d = torch.tensor([10, 20, 30])      # shape: (3,)
print(f"브로드캐스팅 c + d:\n {c + d}")
# 예상 결과:
# tensor([[11, 21, 31],
#         [12, 22, 32],
#         [13, 23, 33]])

# 4. NumPy 비교
# 텐서 a와 b를 NumPy 배열로 변환한 후 동일한 연산을 수행하여 결과를 비교한다.
np_a = a.numpy()
np_b = b.numpy()
np_result = np_a + np_b  # NumPy 배열 덧셈
pt_result = a + b        # PyTorch 텐서 덧셈
print(f"NumPy 덧셈 결과: {np_result}")  # 예상 결과: [ 7  9 11 13 15]
print(f"PyTorch 덧셈 결과: {pt_result}") # 예상 결과: tensor([ 7,  9, 11, 13, 15])

# 5. GPU 성능 비교 (선택)
# 만약 GPU가 사용 가능하면, 대규모 행렬 곱셈을 통해 CPU와 GPU 연산 시간을 비교한다.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 크기가 큰 랜덤 텐서 생성 (10,000 x 10,000)
x_cpu = torch.randn((10000, 10000))
y_cpu = torch.randn((10000, 10000))

# CPU에서의 행렬 곱셈 연산 시간 측정
start = time.time()
_ = torch.mm(x_cpu, y_cpu)
cpu_time = time.time() - start
print(f"CPU matmul time: {cpu_time:.4f} sec")

# GPU가 사용 가능한 경우, 동일한 연산을 GPU에서 수행한다.
if torch.cuda.is_available():
    # 생성한 텐서를 GPU로 이동
    x_gpu = x_cpu.to(device)
    y_gpu = y_cpu.to(device)

    # GPU 연산은 비동기적으로 수행되므로, 결과 측정을 위해 동기화한다.
    torch.cuda.synchronize()
    start = time.time()
    _ = torch.mm(x_gpu, y_gpu)
    torch.cuda.synchronize()
    gpu_time = time.time() - start
    print(f"GPU matmul time: {gpu_time:.4f} sec")

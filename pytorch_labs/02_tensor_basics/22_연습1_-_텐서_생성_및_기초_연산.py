"""
학생 실습 파일
원본 노트북 셀: 41
실습 단위: 연습1 - 텐서 생성 및 기초 연산

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#연습1 - 텐서 생성 및 기초 연산
import torch

# 0부터 1까지 10개의 균등 분포된 값을 가진 텐서 생성
x = torch.linspace(0, 1, steps=10)
# 텐서에 5를 더함
y = x + 5
print("x:", x)
print("x + 5:", y)

#연습2 - 인덱싱과 슬라이싱
# 1부터 16까지의 값을 가진 (4,4) 텐서 생성
x = torch.arange(1, 17).view(4, 4)
print("전체 텐서:\n", x)

# 2행 3열의 원소 선택 (인덱스는 0부터 시작하므로, 2행은 index 1, 3열은 index 2)
element = x[1, 2]
print("2행 3열의 원소:", element)

# 텐서의 마지막 두 행 슬라이싱
last_two_rows = x[2:, :]
print(f"마지막 두 행:\n {last_two_rows}")

#연습3 - 불리언 마스킹
# (5, 5) 크기의 랜덤 텐서 생성 (정규분포를 따름)
x = torch.randn(5, 5)
print(f"원본 텐서:\n {x}")

# 불리언 마스킹: 값이 0보다 작은 원소들만 선택
masked = x[x < 0]
print(f"0보다 작은 원소들:\n {masked}")

#연습4 - 고급 텐서 조작
t1 = torch.tensor([1, 2, 3])
t2 = torch.tensor([4, 5, 6])

# torch.stack()을 사용하여 두 텐서를 새로운 차원에서 쌓기
stacked = torch.stack((t1, t2), dim=0)
print(f"stacked 텐서:\n {stacked}")
print(f"stacked 텐서의 shape: {stacked.shape}")  # 예상: torch.Size([2, 3])

# torch.cat()을 사용하여 두 텐서를 이어 붙여 1차원 텐서 만들기
cat_result = torch.cat((t1, t2), dim=0)
print(f"cat 결과: {cat_result}")  # 예상: tensor([1, 2, 3, 4, 5, 6])

#연습5 - GPU 성능 실험
import torch
import time

size = 5000
# CPU에서의 랜덤 텐서 생성
a_cpu = torch.randn((size, size))
b_cpu = torch.randn((size, size))

# CPU 행렬 곱셈 시간 측정
start = time.time()
_ = torch.mm(a_cpu, b_cpu)
cpu_time = time.time() - start
print(f"CPU matmul time: {cpu_time:.4f} sec")

# GPU 사용 여부 확인 및 연산 수행 (GPU가 있을 경우)
if torch.cuda.is_available():
    device = torch.device("cuda")
    a_gpu = a_cpu.to(device)
    b_gpu = b_cpu.to(device)

    # GPU 연산은 비동기적으로 실행되므로, 동기화 필요
    torch.cuda.synchronize()
    start = time.time()
    _ = torch.mm(a_gpu, b_gpu)
    torch.cuda.synchronize()
    gpu_time = time.time() - start
    print(f"GPU matmul time: {gpu_time:.4f} sec")

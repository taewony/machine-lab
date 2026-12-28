"""
학생 실습 파일
원본 노트북 셀: 38
실습 단위: CPU에서의 행렬 곱셈 수행

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
import torch
import time

size = 10000  # 행렬 크기를 10,000 x 10,000으로 설정

# CPU에서의 행렬 곱셈 수행
a_cpu = torch.rand((size, size))
b_cpu = torch.rand((size, size))

start_time = time.time()
_ = torch.mm(a_cpu, b_cpu)  # 행렬 곱셈
cpu_time = time.time() - start_time
print(f'CPU matmul time: {cpu_time}')

# GPU 사용 시: 동일한 행렬을 GPU로 이동하여 행렬 곱셈 수행
if torch.cuda.is_available():
    a_gpu = a_cpu.to(device)
    b_gpu = b_cpu.to(device)

    # GPU 연산은 비동기적이므로, 연산 완료를 위해 동기화 필요
    torch.cuda.synchronize()
    start_time = time.time()
    _ = torch.mm(a_gpu, b_gpu)
    torch.cuda.synchronize()  # 연산 완료 후 동기화
    gpu_time = time.time() - start_time
    print(f'GPU matmul time: {gpu_time}')

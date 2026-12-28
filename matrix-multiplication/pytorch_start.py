"""
학생 실습 파일
원본 노트북 셀: 7
실습 단위: 파이토치 첫걸음 - 단계별 실습

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
# 파이토치 첫걸음 - 단계별 실습
import torch
import numpy as np

def step1_basic_tensor():
    #1단계: 텐서 기초 - 숫자들의 집합체
    print('=' * 50)
    print('1단계: 텐서가 뭔가요?')
    print('=' * 50)

    # 0차원 텐서 (스칼라)
    scalar = torch.tensor(5.0)
    print(f'스칼라 (0차원): {scalar}, 모양: {scalar.shape}')

    # 1차원 텐서 (벡터)
    vector = torch.tensor([1.0, 2.0, 3.0])
    print(f'벡터 (1차원): {vector}, 모양: {vector.shape}')

    # 2차원 텐서 (행렬)
    matrix = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    print(f'행렬 (2차원):\n{matrix}\n모양: {matrix.shape}')

    print('텐서는 숫자들을 n차원 배열로 정리한 것입니다!\n')

def step2_tensor_operations():
    #2단계: 텐서 연산 - 계산의 마법
    print('=' * 50)
    print('2단계: 텐서로 계산하기')
    print('=' * 50)

    a = torch.tensor([1.0, 2.0, 3.0])
    b = torch.tensor([4.0, 5.0, 6.0])

    print(f'a = {a}')
    print(f'b = {b}')
    print(f'덧셈: a + b = {a + b}')
    print(f'곱셈: a * b = {a * b}')  # 원소별 곱셈
    print(f'내적: a · b = {torch.dot(a, b)}')

    # 브로드캐스팅
    c = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    d = torch.tensor([10.0, 20.0])
    print(f'\n행렬:\n{c}')
    print(f'벡터: {d}')
    print(f'브로드캐스팅 결과:\n{c + d}')
    print('크기가 다른 텐서도 자동으로 맞춰서 계산됩니다!\n')

def step3_gpu_magic():
    #3단계: GPU 활용 - 속도의 차이
    print('=' * 50)
    print("3단계: GPU로 가속하기")
    print('=' * 50)

    # GPU 사용 가능 여부 확인
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'사용 중인 장치: {device}')

    if torch.cuda.is_available():
        print(f'GPU 이름: {torch.cuda.get_device_name(0)}')
        print(f'GPU 메모리: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')

    # 큰 행렬로 속도 비교
    import time

    # CPU 연산
    a_cpu = torch.randn(1000, 1000)
    b_cpu = torch.randn(1000, 1000)

    start_time = time.time()
    c_cpu = torch.matmul(a_cpu, b_cpu)
    cpu_time = time.time() - start_time
    print(f'CPU 연산 시간: {cpu_time:.4f}초')

    if torch.cuda.is_available():
        # GPU 연산
        a_gpu = a_cpu.to(device)
        b_gpu = b_cpu.to(device)

        start_time = time.time()
        c_gpu = torch.matmul(a_gpu, b_gpu)
        torch.cuda.synchronize()  # GPU 연산 완료 대기
        gpu_time = time.time() - start_time
        print(f'GPU 연산 시간: {gpu_time:.4f}초')
        print(f'속도 향상: {cpu_time/gpu_time:.1f}배 빨라짐!')
    else:
        print('GPU가 없어서 CPU로만 실행됩니다. Colab에서 런타임 > 런타임 유형 변경 > GPU 선택하세요!')

def step4_dynamic_graph():
    #4단계: 동적 그래프 체험
    print('=' * 50)
    print('4단계: 동적 그래프의 마법')
    print('=' * 50)

    # 자동 미분 활성화
    x = torch.tensor(2.0, requires_grad=True)
    print(f'입력값 x = {x}')

    # 계산 과정
    y = x ** 2 + 3 * x + 1
    print('함수: y = x² + 3x + 1')
    print(f'x=2일 때 y = {y}')

    # 자동으로 미분 계산!
    y.backward()
    print(f'dy/dx = {x.grad}')
    print('수학적으로 계산하면: dy/dx = 2x + 3 = 2*2 + 3 = 7')
    print('파이토치가 자동으로 미분을 계산했습니다!\n')

def main():
    #전체 실습 실행
    print('파이토치 첫걸음을 시작합니다!')
    print('=' * 50)

    step1_basic_tensor()
    step2_tensor_operations()
    step3_gpu_magic()
    step4_dynamic_graph()

    print('1장 실습 완료! 다음 장에서 더 재미있는 내용이 기다리고 있어요!')

main()

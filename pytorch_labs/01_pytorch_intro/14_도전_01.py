"""
학생 실습 파일
원본 노트북 셀: 16
실습 단위: 도전 01

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#도전 01
import torch
import time
import matplotlib.pyplot as plt

def challenge_01_matrix_multiplication_benchmark():
    #도전 01: 행렬 곱셈 시간 측정 및 비교
    print('도전 01: 행렬 곱셈 성능 벤치마크')
    print('=' * 60)

    # 테스트할 행렬 크기들
    sizes = [100, 300, 500, 800, 1000]
    cpu_times = []
    gpu_times = []

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'테스트 환경: {device}')

    for size in sizes:
        print(f'\n {size}x{size} 행렬 테스트 중...')

        # 랜덤 행렬 생성
        A = torch.randn(size, size)
        B = torch.randn(size, size)

        # CPU 시간 측정
        A_cpu = A.to('cpu')
        B_cpu = B.to('cpu')

        # 워밍업 (첫 실행은 느릴 수 있음)
        _ = torch.matmul(A_cpu, B_cpu)

        start_time = time.time()
        for _ in range(3):  # 3번 실행해서 평균 계산
            result_cpu = torch.matmul(A_cpu, B_cpu)
        cpu_time = (time.time() - start_time) / 3
        cpu_times.append(cpu_time)

        print(f'  CPU 시간: {cpu_time:.4f}초')

        # GPU 시간 측정 (사용 가능한 경우)
        if torch.cuda.is_available():
            A_gpu = A.to(device)
            B_gpu = B.to(device)

            # GPU 워밍업
            _ = torch.matmul(A_gpu, B_gpu)
            torch.cuda.synchronize()

            start_time = time.time()
            for _ in range(3):
                result_gpu = torch.matmul(A_gpu, B_gpu)
            torch.cuda.synchronize()  # GPU 연산 완료 대기
            gpu_time = (time.time() - start_time) / 3
            gpu_times.append(gpu_time)

            print(f'  GPU 시간: {gpu_time:.4f}초')
            print(f'  속도 향상: {cpu_time/gpu_time:.1f}배 ')
        else:
            gpu_times.append(None)
            print('  GPU 없음 - CPU만 사용')

    # 결과 시각화
    plt.figure(figsize=(12, 6))

    # CPU 결과 플롯
    plt.subplot(1, 2, 1)
    plt.plot(sizes, cpu_times, 'o-', color='red', linewidth=2, markersize=8, label='CPU')
    if torch.cuda.is_available():
        plt.plot(sizes, gpu_times, 's-', color='blue', linewidth=2, markersize=8, label='GPU')
        plt.legend()
    plt.xlabel('행렬 크기 (N×N)')
    plt.ylabel('시간 (초)')
    plt.title('행렬 곱셈 성능 비교')
    plt.grid(True, alpha=0.3)
    plt.yscale('log')  # 로그 스케일로 차이를 명확히

    # 속도 향상 비율 플롯
    if torch.cuda.is_available():
        plt.subplot(1, 2, 2)
        speedup = [cpu/gpu for cpu, gpu in zip(cpu_times, gpu_times)]
        plt.bar(range(len(sizes)), speedup, color='green', alpha=0.7)
        plt.xlabel('행렬 크기')
        plt.ylabel('속도 향상 (배수)')
        plt.title('GPU 속도 향상 비율')
        plt.xticks(range(len(sizes)), [f'{s}×{s}' for s in sizes])

        # 수치 표시
        for i, v in enumerate(speedup):
            plt.text(i, v + 0.1, f'{v:.1f}×', ha='center', va='bottom')

    plt.tight_layout()
    plt.show()

    # 결과 요약
    print("\n벤치마크 결과 요약:")
    print("-" * 40)
    for i, size in enumerate(sizes):
        if torch.cuda.is_available() and gpu_times[i]:
            print(f'{size:4d}×{size:<4d}: CPU {cpu_times[i]:.4f}s, GPU {gpu_times[i]:.4f}s, 향상 {cpu_times[i]/gpu_times[i]:.1f}배')
        else:
            print(f'{size:4d}×{size:<4d}: CPU {cpu_times[i]:.4f}s')

    return cpu_times, gpu_times

# 실행
challenge_01_matrix_multiplication_benchmark()

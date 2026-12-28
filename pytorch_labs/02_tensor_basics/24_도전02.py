"""
학생 실습 파일
원본 노트북 셀: 44
실습 단위: 도전02

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#도전02
import time

def performance_race():
    sizes = [100, 500, 1000, 2000]

    for size in sizes:
        print(f"\n{size}×{size} 행렬 레이스!")

        # 테스트 데이터 준비
        a = torch.randn(size, size)
        b = torch.randn(size, size)

        # CPU 타이머 시작
        start = time.time()
        cpu_result = torch.matmul(a, b)
        cpu_time = time.time() - start

        print(f"CPU: {cpu_time:.4f}초")

        if torch.cuda.is_available():
            # GPU로 이동
            a_gpu = a.cuda()
            b_gpu = b.cuda()

            # GPU 타이머 시작
            torch.cuda.synchronize()
            start = time.time()
            gpu_result = torch.matmul(a_gpu, b_gpu)
            torch.cuda.synchronize()
            gpu_time = time.time() - start

            print(f"GPU: {gpu_time:.4f}초")
            print(f"승자: GPU가 {cpu_time/gpu_time:.1f}배 빠름!")
        else:
            print("GPU가 없어서 CPU만 경주했어요...")

# 실행
performance_race()

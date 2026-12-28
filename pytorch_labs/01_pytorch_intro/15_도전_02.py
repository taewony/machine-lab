"""
학생 실습 파일
원본 노트북 셀: 17
실습 단위: 도전 02

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#도전 02
import torch
import matplotlib.pyplot as plt
import numpy as np

def challenge_02_conditional_operations():
    #도전 02: 조건부 연산으로 동적 그래프 만들기
    print("도전 02: 조건부 연산 동적 그래프")
    print("=" * 50)

    def conditional_function(x):
        """
        조건부 함수: x > 0이면 x², x ≤ 0이면 |x|
        """
        # 동적 그래프의 핵심: 런타임에 조건 판단!
        if x > 0:
            print(f"  양수 감지: x={x:.2f} → x² 계산")
            return x ** 2
        else:
            print(f"  음수/0 감지: x={x:.2f} → |x| 계산")
            return torch.abs(x)

    # 방법 1: 단일 값으로 테스트
    print("방법 1: 단일 값 테스트")
    test_values = [-3.0, -1.0, 0.0, 1.0, 3.0]

    for val in test_values:
        x = torch.tensor(val, requires_grad=True)
        y = conditional_function(x)
        y.backward()
        print(f"    x={val:4.1f} → y={y.item():5.2f}, dy/dx={x.grad.item():5.2f}")
        x.grad.zero_()  # 그래디언트 초기화

    # 방법 2: torch.where를 사용한 벡터화 버전
    print("\n 방법 2: 벡터화된 조건부 연산")

    def vectorized_conditional(x):
        #벡터 전체에 조건부 연산 적용
        return torch.where(x > 0, x**2, torch.abs(x))

    # 테스트 데이터 생성
    x_range = torch.linspace(-3, 3, 100, requires_grad=True)
    y_result = vectorized_conditional(x_range)

    # 전체에 대한 스칼라 손실 함수 (예: 평균)
    loss = y_result.mean()
    loss.backward()

    # 시각화
    plt.figure(figsize=(15, 5))

    # 함수 그래프
    plt.subplot(1, 3, 1)
    x_np = x_range.detach().numpy()
    y_np = y_result.detach().numpy()
    plt.plot(x_np, y_np, 'b-', linewidth=2, label='조건부 함수')
    plt.axhline(0, color='k', linestyle='--', alpha=0.3)
    plt.axvline(0, color='k', linestyle='--', alpha=0.3)
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.title('조건부 함수: x>0이면 x², 아니면 |x|')
    plt.grid(True, alpha=0.3)
    plt.legend()

    # 그래디언트 시각화
    plt.subplot(1, 3, 2)
    grad_np = x_range.grad.numpy()
    plt.plot(x_np, grad_np, 'r-', linewidth=2, label="df/dx")
    plt.axhline(0, color='k', linestyle='--', alpha=0.3)
    plt.axvline(0, color='k', linestyle='--', alpha=0.3)
    plt.xlabel('x')
    plt.ylabel("f'(x)")
    plt.title('자동 계산된 그래디언트')
    plt.grid(True, alpha=0.3)
    plt.legend()

    # 이론적 그래디언트와 비교
    plt.subplot(1, 3, 3)
    theoretical_grad = np.where(x_np > 0, 2*x_np, np.where(x_np < 0, -1, 0))
    plt.plot(x_np, grad_np, 'r-', linewidth=2, label='PyTorch 자동미분')
    plt.plot(x_np, theoretical_grad, 'g--', linewidth=2, label='이론적 계산')
    plt.xlabel('x')
    plt.ylabel("f'(x)")
    plt.title('자동미분 vs 이론값 비교')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.show()

    # 방법 3: 더 복잡한 조건부 연산
    print("\n방법 3: 복잡한 다중 조건")

    def complex_conditional(x):
        #더 복잡한 조건부 함수
        conditions = [
            x < -1,      # 매우 음수
            (x >= -1) & (x < 0),  # 약간 음수
            (x >= 0) & (x < 1),   # 약간 양수
            x >= 1       # 매우 양수
        ]

        choices = [
            x**3,        # 세제곱
            torch.abs(x), # 절댓값
            x**2,        # 제곱
            torch.log(x + 1)  # 로그
        ]

        # 다중 조건 처리
        result = torch.zeros_like(x)
        for condition, choice in zip(conditions, choices):
            result = torch.where(condition, choice, result)

        return result

    # 복잡한 함수 테스트
    x_test = torch.linspace(-2, 3, 200, requires_grad=True)
    y_complex = complex_conditional(x_test)
    loss_complex = y_complex.mean()
    loss_complex.backward()

    # 결과 출력
    sample_points = [-1.5, -0.5, 0.5, 1.5]
    print("복잡한 조건부 함수 결과:")
    for point in sample_points:
        idx = torch.argmin(torch.abs(x_test - point))
        x_val = x_test[idx].item()
        y_val = y_complex[idx].item()
        grad_val = x_test.grad[idx].item()
        print(f"  x={x_val:5.2f} → f(x)={y_val:6.3f}, f'(x)={grad_val:6.3f}")

# 실행
challenge_02_conditional_operations()

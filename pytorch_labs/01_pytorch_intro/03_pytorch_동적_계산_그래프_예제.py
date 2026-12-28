"""
학생 실습 파일
원본 노트북 셀: 3
실습 단위: PyTorch: 동적 계산 그래프 예제

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
# PyTorch: 동적 계산 그래프 예제
import torch

x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x * 2
z = y.sum()
z.backward()
print(f'x.grad: {x.grad}')  # x.grad는 동적으로 계산된 미분값 출력

"""
학생 실습 파일
원본 노트북 셀: 2
실습 단위: 동적 계산 그래프 정의

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
import torch

# 동적 계산 그래프 정의
x = torch.tensor(2.0, requires_grad=True)
y = x**2 + 3*x + 4

print(f'y 값: {y.item()}')

# y를 x에 대해 미분하여 기울기 계산
y.backward()
print(f'x에 대한 기울기: {x.grad.item()}')

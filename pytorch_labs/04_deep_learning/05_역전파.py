"""
학생 실습 파일
원본 노트북 셀: 50
실습 단위: 역전파

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#역전파
import torch

# 1. x에 대해 자동 미분 활성화 (requires_grad=True)
x = torch.tensor(2.0, requires_grad=True)

# 2. 함수 계산: y = x^2 + 3x + 4
y = x**2 + 3*x + 4

# 3. 역전파 실행: y를 x에 대해 미분하여 기울기를 계산
y.backward()

# 4. 결과 출력: x에 대한 기울기
print(f"x에 대한 기울기: {x.grad}")  # 예상 결과: tensor(7.)

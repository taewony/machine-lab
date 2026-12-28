"""
학생 실습 파일
원본 노트북 셀: 48
실습 단위: 손실계산

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#손실계산
import torch
import torch.nn as nn

# 예제: y = 2x + 1 관계의 선형 회귀 모델
# 입력 데이터 (x)와 실제 정답 (y_true) 생성
x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
y_true = 2 * x + 1

# 임의의 모델 예측 값 (예: 실제 값보다 약간 차이가 있는 예측값)
model_output = torch.tensor([[2.5], [3.5], [4.5], [5.5]])

# 평균 제곱 오차(MSE) 손실 함수 정의
criterion = nn.MSELoss()

# 손실 계산
loss = criterion(model_output, y_true)
print(f"손실 값 (MSE): {loss.item()}")

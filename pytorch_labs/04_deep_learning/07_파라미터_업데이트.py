"""
학생 실습 파일
원본 노트북 셀: 52
실습 단위: 파라미터 업데이트

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#파라미터 업데이트
import torch
import torch.nn as nn
import torch.optim as optim

# 선형 회귀 모델 정의: y = Wx + b
class LinearRegressionModel(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(LinearRegressionModel, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.linear(x)

# 예제 데이터: y = 2x + 1 관계를 따르는 데이터
x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
y_true = 2 * x + 1

# 모델, 손실 함수, 옵티마이저 설정
model = LinearRegressionModel(1, 1)
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# 학습 과정: 100 에폭 동안 파라미터 업데이트 수행
for epoch in range(100):
    optimizer.zero_grad()               # 이전 기울기 초기화
    pred = model(x)                     # 순전파: 모델 예측값 계산
    loss = criterion(pred, y_true)      # 손실 계산: 예측과 실제값 간의 차이 측정
    loss.backward()                     # 역전파: 손실을 각 파라미터로 전파하여 기울기 계산
    optimizer.step()                    # 파라미터 업데이트: 기울기와 학습률을 이용하여 가중치 조정

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

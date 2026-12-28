import numpy as np

# 1. 학습 데이터 준비 (정답 규칙: y = 2x + 1)
x = np.array([1, 2, 3, 4], dtype=float)
y = np.array([3, 5, 7, 9], dtype=float)

# 2. 가중치(w)와 편향(b) 무작위(또는 0) 초기화
w = 0.0
b = 0.0

learning_rate = 0.05  # 학습률 (한 번에 수정할 보폭)
epochs = 1000         # 반복 학습 횟수

# 3. 경사하강법으로 MSE 최소화 학습
for epoch in range(epochs):
    # 예측값 계산 (y_pred = wx + b)
    y_pred = w * x + b
    
    # 오차 및 MSE(평균제곱오차) 계산
    error = y_pred - y
    mse = np.mean(error ** 2)
    
    # MSE를 w와 b로 각각 편미분한 기울기(Gradient) 계산
    dw = 2 * np.mean(error * x)
    db = 2 * np.mean(error)
    
    # 기울기의 반대 방향으로 w, b 업데이트
    w -= learning_rate * dw
    b -= learning_rate * db
    
    # 200번마다 학습 과정 출력
    if epoch % 200 == 0:
        print(f"Epoch {epoch:4d} | MSE: {mse:.6f} | w: {w:.4f}, b: {b:.4f}")

print(f"\n최종 학습 결과 -> y = {w:.2f}x + {b:.2f}")

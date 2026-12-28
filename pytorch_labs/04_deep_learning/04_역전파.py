"""
학생 실습 파일
원본 노트북 셀: 49
실습 단위: 역전파

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#역전파
# 실제 가격은 11천원이었는데 우리가 13천원으로 예측 → 2천원 차이!
actual_price = 11
predicted_price = 13
error = predicted_price - actual_price  # 오차: +2

# 역전파: 오차를 거슬러 올라가며 가중치 수정
print(f"오차: {error}천원 (너무 비싸게 예측)")
print("가중치를 조금 줄여야겠다...")

# 기존 모델 파라미터
weight = 2
bias = 3

# 가중치 업데이트 (매우 간단화된 버전)
learning_rate = 0.01
weight = weight - learning_rate * error * size  # 2 - 0.01 * 2 * 5 = 1.9
bias = bias - learning_rate * error             # 3 - 0.01 * 2 = 2.98

print(f"새로운 가중치: {weight:.2f}, 새로운 편향: {bias:.2f}")

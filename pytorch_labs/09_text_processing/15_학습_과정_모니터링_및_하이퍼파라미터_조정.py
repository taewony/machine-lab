"""
학생 실습 파일
원본 노트북 셀: 101
실습 단위: 학습 과정 모니터링 및 하이퍼파라미터 조정

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#학습 과정 모니터링 및 하이퍼파라미터 조정
import matplotlib.pyplot as plt

# 가상의 학습 기록 (실제 학습 시 history 객체 활용)
epochs = [1, 2, 3, 4, 5]
train_loss = [1.2, 0.9, 0.7, 0.6, 0.5]  # 예시 데이터
val_loss = [1.3, 1.0, 0.8, 0.7, 0.7]    # 예시 데이터

plt.figure(figsize=(10, 5))
plt.plot(epochs, train_loss, marker='o', label='훈련 손실')
plt.plot(epochs, val_loss, marker='o', label='검증 손실')
plt.xlabel('에포크')
plt.ylabel('손실')
plt.title('훈련 및 검증 손실 변화')
plt.legend()
plt.show()

"""
학생 실습 파일
원본 노트북 셀: 94
실습 단위: 학습 과정 시각화 및 하이퍼파라미터 조정

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#학습 과정 시각화 및 하이퍼파라미터 조정
import matplotlib.pyplot as plt

# 예시: 학습 과정 동안 손실과 정확도를 기록했다고 가정
epochs = [1, 2, 3, 4, 5]
train_loss = [1.2, 0.9, 0.7, 0.6, 0.5]  # 가상 데이터
train_accuracy = [70, 75, 80, 85, 88]     # 가상 데이터

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(epochs, train_loss, marker='o', label='Train Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('훈련 손실 변화')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epochs, train_accuracy, marker='o', label='Train Accuracy', color='green')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.title('훈련 정확도 변화')
plt.legend()
plt.show()

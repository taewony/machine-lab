"""
학생 실습 파일
원본 노트북 셀: 54
실습 단위: 입력 값 생성: -10부터 10까지 균일하게 분포된 400개의 값

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
import numpy as np
import matplotlib.pyplot as plt

# 입력 값 생성: -10부터 10까지 균일하게 분포된 400개의 값
x = np.linspace(-10, 10, 400)

# Sigmoid 함수
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Tanh 함수
def tanh(x):
    return np.tanh(x)

# ReLU 함수
def relu(x):
    return np.maximum(0, x)

# 활성화 함수 계산
y_sigmoid = sigmoid(x)
y_tanh = tanh(x)
y_relu = relu(x)

# 하나의 Figure 안에 3개의 Subplot(1행 3열)을 생성
plt.figure(figsize=(12, 4))

# 1) Sigmoid
plt.subplot(1, 3, 1)
plt.plot(x, y_sigmoid, label='Sigmoid', color='blue')
plt.xlabel('Input')
plt.ylabel('Output')
plt.title('Sigmoid')
plt.grid(True)
plt.legend()

# 2) Tanh
plt.subplot(1, 3, 2)
plt.plot(x, y_tanh, label='Tanh', color='orange')
plt.xlabel('Input')
plt.title('Tanh')
plt.grid(True)
plt.legend()

# 3) ReLU
plt.subplot(1, 3, 3)
plt.plot(x, y_relu, label='ReLU', color='green')
plt.xlabel('Input')
plt.title('ReLU')
plt.grid(True)
plt.legend()

# 서브플롯 간 여백 조정
plt.tight_layout()

plt.show()

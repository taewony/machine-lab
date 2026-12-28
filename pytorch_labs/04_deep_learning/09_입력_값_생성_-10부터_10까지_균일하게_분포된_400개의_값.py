"""
학생 실습 파일
원본 노트북 셀: 56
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

# Tanh 함수 (numpy 내장 함수 사용)
def tanh(x):
    return np.tanh(x)

# ReLU 함수
def relu(x):
    return np.maximum(0, x)

# 활성화 함수 계산
y_sigmoid = sigmoid(x)
y_tanh = tanh(x)
y_relu = relu(x)

# 그래프 시각화
plt.figure(figsize=(8, 6))
plt.plot(x, y_sigmoid, label='Sigmoid')
plt.plot(x, y_tanh, label='Tanh')
plt.plot(x, y_relu, label='ReLU')
plt.xlabel('Input')
plt.ylabel('Output')
plt.title('Activation Functions Comparison')
plt.legend()
plt.grid(True)
plt.show()

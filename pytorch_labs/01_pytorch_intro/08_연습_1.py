"""
학생 실습 파일
원본 노트북 셀: 9
실습 단위: 연습 1

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#연습 1
#yTorch (동적 계산 그래프 방식) 예제
import torch

# 변수 x를 선언하며 자동 미분 활성화
x = torch.tensor(2.0, requires_grad=True)
# y = x^2 + 3x + 4 계산
y = x**2 + 3*x + 4
# y를 x에 대해 미분 (역전파 수행)
y.backward()
print(f'PyTorch - x에 대한 기울기: {x.grad}')  # 예상 결과: tensor(7.)

#TensorFlow (정적 계산 그래프 방식 – TensorFlow 1.x 스타일) 예제
import tensorflow as tf

# 변수 x 선언
x = tf.Variable(2.0)
# GradientTape를 사용하여 y 계산 및 미분 기록
with tf.GradientTape() as tape:
    y = x**2 + 3*x + 4
# x에 대한 기울기 계산
grad = tape.gradient(y, x)
print(f'TensorFlow - x에 대한 기울기: {grad.numpy()}')  # 예상 결과: 7.0

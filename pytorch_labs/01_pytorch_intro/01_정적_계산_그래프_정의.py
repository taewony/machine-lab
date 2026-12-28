"""
학생 실습 파일
원본 노트북 셀: 1
실습 단위: 정적 계산 그래프 정의

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
import tensorflow as tf


# 정적 계산 그래프 정의
x = tf.Variable(2.0, name='x')

# GradientTape 사용하여 y 계산 및 기울기 추적
with tf.GradientTape() as tape:
    y = x**2 + 3*x + 4  # y 계산
    grad = tape.gradient(y, x)  # x에 대한 기울기 계산

# 결과 출력
print(f'y 값: {y.numpy()}')
print(f'x에 대한 기울기: {grad.numpy()}')

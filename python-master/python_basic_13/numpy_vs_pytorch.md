import numpy as np
import torch

# (1 × 7)의 크기를 가지는 벡터
t = np.array([0., 1., 2., 3., 4., 5., 6.])
# 파이썬으로 설명하면 List를 생성해서 np.array로 1차원 array로 변환함.
print(t)

print('Rank of t: ', t.ndim)
print('Shape of t: ', t.shape)
print('t[0] t[1] t[-1] = ', t[0], t[1], t[-1]) # 인덱스를 통한 원소 접근
print('t[2:5] t[4:-1]  = ', t[2:5], t[4:-1]) # [시작 번호 : 끝 번호]로 범위 지정을 통해 가져온다.
print('t[:2] t[3:]     = ', t[:2], t[3:]) # 시작 번호를 생략한 경우와 끝 번호를 생략한 경우

# dimension, shape, size

n = np.array([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.], [10., 11., 12.]])
print(n)
print('Rank  of n: ', n.ndim)
print('Shape of n: ', n.shape)
print('Size of n: ', n.size)

t = torch.tensor([0., 1., 2., 3., 4., 5., 6.])
print(t)
print(t.dim())  # rank. 즉, 차원
print(t.shape)  # shape
print(t.numel()) # size

t = torch.tensor([1, 2, 3, 4, 5, 6])
t = t.reshape(2, 3)
print(t)
print(t.dim())  # rank. 즉, 차원
print(t.shape)  # shape
print(t.numel()) # size

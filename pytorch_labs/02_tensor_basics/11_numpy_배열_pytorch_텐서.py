"""
학생 실습 파일
원본 노트북 셀: 29
실습 단위: NumPy 배열 → PyTorch 텐서

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#NumPy 배열 → PyTorch 텐서
import numpy as np
import torch

np_arr = np.array([1, 2, 3])
tensor_from_np = torch.from_numpy(np_arr)
print(f'tensor_from_np: {tensor_from_np}')

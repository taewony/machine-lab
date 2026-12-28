"""
학생 실습 파일
원본 노트북 셀: 32
실습 단위: NumPy 배열 생성

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
import numpy as np
import torch

# NumPy 배열 생성
np_arr = np.array([1, 2, 3])
# NumPy 배열을 PyTorch 텐서로 변환 (메모리 공유)
tensor_from_np = torch.from_numpy(np_arr)
print(f'변환 전 tensor_from_np: {tensor_from_np}')

# NumPy 배열의 첫 번째 원소 수정
np_arr[0] = 100
print(f'변경 후 tensor_from_np: {tensor_from_np}')

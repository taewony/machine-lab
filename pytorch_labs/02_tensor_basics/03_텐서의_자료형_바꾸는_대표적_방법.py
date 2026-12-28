"""
학생 실습 파일
원본 노트북 셀: 21
실습 단위: 텐서의 자료형 바꾸는 대표적 방법

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#텐서의 자료형 바꾸는 대표적 방법
import torch

# 1. 기본 텐서 생성 (정수형)
int_tensor = torch.tensor([1, 2, 3], dtype=torch.int32)
print(f'int_tensor: {int_tensor}')
print(f'int_tensor dtype: {int_tensor.dtype}')

# 2. float형으로 변환
float_tensor = int_tensor.float()
print(f"\nfloat_tensor: {float_tensor}")
print(f"float_tensor dtype: {float_tensor.dtype}")

# 3. long형으로 변환
long_tensor = int_tensor.long()
print(f"\nlong_tensor: {long_tensor}")
print(f"long_tensor dtype: {long_tensor.dtype}")

# 4. double형(64비트 실수형)으로 변환
double_tensor = int_tensor.double()
print(f"\ndouble_tensor: {double_tensor}")
print(f"double_tensor dtype: {double_tensor.dtype}")

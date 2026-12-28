"""
학생 실습 파일
원본 노트북 셀: 19
실습 단위: (1) 리스트나 배열로부터 직접 생성

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
# (1) 리스트나 배열로부터 직접 생성
import torch

# 1차원 텐서
tensor1d = torch.tensor([1, 2, 3])
print(f'1차원 텐서: {tensor1d}')

# 2차원 텐서
tensor2d = torch.tensor([[1, 2, 3],
                         [4, 5, 6]])
print(f'2차원 텐서:\n {tensor2d}')

#(2) 특수 함수로 생성
# zeros, ones, full
zeros_tensor = torch.zeros((3, 3))
ones_tensor = torch.ones((2, 4))
full_tensor = torch.full((2, 2), 7)  # 2x2 텐서를 7로 채움

# arange, linspace
arange_tensor = torch.arange(0, 10, step=2)  # 0,2,4,6,8
linspace_tensor = torch.linspace(0, 1, steps=5)  # 0, 0.25, 0.5, 0.75, 1

print(f'zeros_tensor:\n {zeros_tensor}')
print(f'ones_tensor:\n {ones_tensor}')
print(f'full_tensor:\n {full_tensor}')
print(f'arange_tensor: {arange_tensor}')
print(f'linspace_tensor: {linspace_tensor}')


#(3) 무작위 텐서 생성
# rand: [0,1) 범위의 균일 분포
rand_tensor = torch.rand((3, 3))

# randn: 평균 0, 표준편차 1의 정규분포
randn_tensor = torch.randn((2, 2))

print(f'rand_tensor:\n {rand_tensor}')
print(f'randn_tensor:\n {randn_tensor}')

#(4) 데이터 타입 설정
# float 텐서
float_tensor = torch.tensor([1, 2, 3], dtype=torch.float32)

# int 텐서
int_tensor = torch.tensor([1, 2, 3], dtype=torch.int64)

print(f'float_tensor dtype: {float_tensor.dtype}')
print(f'int_tensor dtype: {int_tensor.dtype}')

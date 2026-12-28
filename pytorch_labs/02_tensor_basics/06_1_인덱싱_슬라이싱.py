"""
학생 실습 파일
원본 노트북 셀: 24
실습 단위: (1) 인덱싱, 슬라이싱

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#(1) 인덱싱, 슬라이싱
import torch

tensor2d = torch.tensor([[10, 20, 30],
                         [40, 50, 60],
                         [70, 80, 90]])

# 특정 요소: (0,1)
print(f'tensor2d[0, 1] = {tensor2d[0, 1]}')  # 20

# 행 슬라이싱: 1행부터 끝까지
print(f'tensor2d[1:, :] =\n {tensor2d[1:, :]}')

#(2) 불리언 마스킹
mask = tensor2d > 50
print(f'mask:\n {mask}')
print(f'50보다 큰 값들: {tensor2d[mask]}')

#(3) 차원 변경 (Reshape)
tensor_flat = torch.arange(6)  # [0,1,2,3,4,5]
reshaped = tensor_flat.view(2, 3)
print(f'reshaped:\n {reshaped}')

"""
학생 실습 파일
원본 노트북 셀: 28
실습 단위: (1) 텐서 합치기: torch.cat, torch.stack

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#(1) 텐서 합치기: torch.cat, torch.stack
t1 = torch.tensor([1, 2, 3])
t2 = torch.tensor([4, 5, 6])

# cat: 주어진 차원을 따라 텐서를 이어 붙임
cat_result = torch.cat((t1, t2), dim=0)  # shape: (6,)
print(f'cat_result: {cat_result}')

# stack: 새 차원을 만들어 텐서를 쌓음
stack_result = torch.stack((t1, t2), dim=0)  # shape: (2, 3)
print(f'stack_result:\n {stack_result}')

#(2) 텐서 나누기: torch.split, torch.chunk
big_tensor = torch.arange(10)  # [0,1,2,3,4,5,6,7,8,9]

# split: 특정 크기씩 잘라 리스트로 반환
split_result = torch.split(big_tensor, split_size_or_sections=3)
print(f'split_result: {split_result}')

# chunk: 개수 기준으로 나눔
chunk_result = torch.chunk(big_tensor, chunks=3)
print(f'chunk_result: {chunk_result}')

#(3) 차원 조작: transpose, permute, squeeze, unsqueeze
matrix = torch.tensor([[1, 2, 3],
                       [4, 5, 6]])

transposed = matrix.t()  # 또는 matrix.transpose(0, 1)
print(f'transposed:\n {transposed}')

# 3차원 예시
tensor_3d = torch.randn(2, 3, 4)
permute_result = tensor_3d.permute(2, 1, 0)  # 차원 순서 바꾸기

# squeeze/unsqueeze: 차원이 1인 축을 제거/추가
x = torch.tensor([[[1, 2, 3]]])  # shape (1,1,3)
squeezed = x.squeeze()           # shape (3,)
unsqueezed = squeezed.unsqueeze(0)  # shape (1,3)

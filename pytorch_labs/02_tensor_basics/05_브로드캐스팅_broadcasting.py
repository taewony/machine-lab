"""
학생 실습 파일
원본 노트북 셀: 23
실습 단위: 브로드캐스팅(Broadcasting)

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#브로드캐스팅(Broadcasting)
import torch

# a: shape (3,)
a = torch.tensor([1, 2, 3])
# b: shape (1,)
b = torch.tensor([10])

# 브로드캐스팅: b가 자동으로 [10, 10, 10]으로 확장됨
print(f'a + b = {a + b}')  # tensor([11, 12, 13])

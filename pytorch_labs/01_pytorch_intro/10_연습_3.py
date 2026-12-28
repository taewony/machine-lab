"""
학생 실습 파일
원본 노트북 셀: 11
실습 단위: 연습 3

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#연습 3
import torch

# 두 개의 텐서 생성
a = torch.tensor([1, 2, 3])
b = torch.tensor([4, 5, 6])

# 덧셈 연산
sum_result = a + b
# 곱셈 연산 (원소별 곱셈)
mul_result = a * b

print(f'두 텐서의 덧셈 결과: {sum_result}')        # 예상 결과: tensor([5, 7, 9])
print(f'두 텐서의 곱셈 결과: {mul_result}')          # 예상 결과: tensor([4, 10, 18])

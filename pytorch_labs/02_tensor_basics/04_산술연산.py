"""
학생 실습 파일
원본 노트북 셀: 22
실습 단위: 산술연산

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#산술연산
#(1) 덧셈, 뺄셈, 곱셈, 나눗셈
import torch

a = torch.tensor([1, 2, 3])
b = torch.tensor([4, 5, 6])

print(f"a + b = {a + b}")      # tensor([5, 7, 9])
print(f"b - a = {b - a}")      # tensor([3, 3, 3])
print(f"a * b = {a * b}")      # tensor([4, 10, 18])
print(f"b / a = {b / a}")      # tensor([4.0000, 2.5000, 2.0000])

#(2) 스칼라와의 연산
print(f"a + 10 = {a + 10}")    # tensor([11, 12, 13])
print(f"b * 2 = {b * 2}")      # tensor([8, 10, 12])

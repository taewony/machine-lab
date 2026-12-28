"""
학생 실습 파일
원본 노트북 셀: 51
실습 단위: 벡터 입력의 역전파

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#벡터 입력의 역전파
import torch

# 2차원 입력 텐서 생성 (requires_grad=True)
x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)

# 간단한 함수: 각 요소를 제곱하여 모두 더함
y = (x ** 2).sum()

# 역전파 실행: 전체 합에 대한 x의 기울기를 계산
y.backward()

# 결과 출력: 각 요소에 대한 기울기
print(f"x의 기울기:\n {x.grad}")
# 예상: 각 요소에 대해 미분 값은 2*x이므로,
# tensor([[2.0, 4.0],
#         [6.0, 8.0]])

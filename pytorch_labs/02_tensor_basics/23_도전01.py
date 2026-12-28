"""
학생 실습 파일
원본 노트북 셀: 43
실습 단위: 도전01

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#도전01
# 시작: 1차원 텐서 [1, 2, 3, 4, 5, 6]
original = torch.tensor([1, 2, 3, 4, 5, 6])

# 1단계: 2×3 행렬로 변형
step1 = original.reshape(2, 3)

# 2단계: 전치 (transpose)
step2 = step1.T

# 3단계: 다시 1차원으로 평면화
step3 = step2.flatten()

# 4단계: 결과 비교
print(f"원본: {original}")
print(f"최종: {step3}")
print(f"같은가? {torch.equal(original, step3)}")

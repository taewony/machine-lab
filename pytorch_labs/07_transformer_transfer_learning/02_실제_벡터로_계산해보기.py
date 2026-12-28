"""
학생 실습 파일
원본 노트북 셀: 73
실습 단위: 실제 벡터로 계산해보기

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
# 실제 벡터로 계산해보기
word_vectors = {
    "The": [0.1, 0.2, 0.3],
    "cat": [0.5, 0.8, 0.2],
    "sat": [0.7, 0.1, 0.9],
    "on": [0.2, 0.6, 0.4],
    "the": [0.1, 0.2, 0.3],
    "mat": [0.8, 0.3, 0.5]
}

# "cat"의 새로운 표현 계산
new_cat_vector = []
for dim in range(3):  # 3차원 벡터
    weighted_sum = (
        0.1 * word_vectors["The"][dim] +
        1.0 * word_vectors["cat"][dim] +
        0.8 * word_vectors["sat"][dim] +
        0.3 * word_vectors["on"][dim] +
        0.1 * word_vectors["the"][dim] +
        0.6 * word_vectors["mat"][dim]
    )
    new_cat_vector.append(weighted_sum)

print(f"기존 'cat' 벡터: {word_vectors['cat']}")
print(f"새로운 'cat' 벡터: {new_cat_vector}")
print("이제 'cat'는 '앉는 행동'과 '매트' 정보까지 포함!")

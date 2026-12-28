# 순서 기준: [영어, 국어, 수학]
scores = {
    '철수':[1,2,3],
    '영희':[2,3,4],
    '민수': [78, 85, 89]
}

# 1. 딕셔너리 원본 전체 그대로 출력
print(scores)
print('-' * 30)

# 2. 학생별로 보기 좋게 한 줄씩 모두 출력
for name, score_list in scores.items():
    eng, kor, math = score_list  # 리스트의 3개 값을 각 변수에 언패킹
    print(f'{name}: 영어={eng}, 국어={kor}, 수학={math}')
"""
학생 실습 파일
원본 노트북 셀: 109
실습 단위: 직관적 이해: 아이가 자전거 타는 법 배우기

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
# 직관적 이해: 아이가 자전거 타는 법 배우기

mastered_bicycle = False   # ← 여기서 초기화

def try_pedaling():
    # 페달 밟기 시도 (예시용 랜덤 반환)
    import random
    return random.choice(['왼발', '오른발'])

def stayed_balanced():
    # 균형 유지 여부 (예시용 랜덤)
    import random
    return random.random() > 0.3

def update_strategy(action, reward):
    # 전략 업데이트(여기선 생략)
    pass

while not mastered_bicycle:
    action = try_pedaling()
    balanced = stayed_balanced()      # 균형 유지 여부 확인

    if balanced:
        reward = +10
        print("잘했어! 계속해!")
    else:
        reward = -5
        print("아야! 다시 시도해보자")

    update_strategy(action, reward)

    # 예시: 충분히 많이 성공하면 마스터했다고 치기
    # 추후 실제론 성공 카운트를 세거나, 일정 확률로 True 전환해보기!!
    import random
    if random.random() > 0.95:
        mastered_bicycle = True

print("자전거 타기 마스터!")

"""
학생 실습 파일
원본 노트북 셀: 86
실습 단위: NLP 파이프라인 단계별 시연

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
def nlp_pipeline_demo():
    #NLP 파이프라인 단계별 시연

    # 1단계: 원본 텍스트
    raw_text = "이 영화는 정말 재미있었어요! 배우들 연기가 훌륭했습니다."
    print(f"원본: {raw_text}")

    # 2단계: 토큰화 (단어 분리)
    tokens = ["이", "영화는", "정말", "재미있었어요", "!", "배우들", "연기가", "훌륭했습니다", "."]
    print(f"토큰화: {tokens}")

    # 3단계: 정제 (불필요한 요소 제거)
    cleaned = ["영화", "정말", "재미있었어요", "배우들", "연기", "훌륭했습니다"]
    print(f"정제: {cleaned}")

    # 4단계: 수치화 (단어 → 숫자)
    vectorized = [45, 123, 892, 156, 234, 567]
    print(f"수치화: {vectorized}")

    # 5단계: AI 모델 예측
    prediction = {"감정": "긍정", "확률": 0.94}
    print(f"예측: {prediction}")

# 실행
nlp_pipeline_demo()

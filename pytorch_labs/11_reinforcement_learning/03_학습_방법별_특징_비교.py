"""
학생 실습 파일
원본 노트북 셀: 111
실습 단위: 학습 방법별 특징 비교

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
def learning_methods_comparison():
    #학습 방법별 특징 비교

    methods = {
        "지도학습": {
            "데이터": "정답이 있는 데이터",
            "목표": "정답 맞추기",
            "예시": "이 사진은 고양이입니다",
            "실생활": "이메일 스팸 분류"
        },
        "비지도학습": {
            "데이터": "정답이 없는 데이터",
            "목표": "패턴 찾기",
            "예시": "비슷한 고객들 그룹화",
            "실생활": "고객 세분화"
        },
        "강화학습": {
            "데이터": "환경과의 상호작용",
            "목표": "보상 최대화",
            "예시": "게임에서 이기는 방법 학습",
            "실생활": "자율주행, 로봇 제어"
        }
    }

    print("학습 방법 비교표")
    print("=" * 60)

    for method, details in methods.items():
        print(f"\n {method}:")
        for key, value in details.items():
            print(f"   • {key}: {value}")

    print("\n강화학습의 특별함:")
    print("   스스로 데이터를 만들며 학습")
    print("   장기적 관점에서 최적 전략 수립")
    print("   복잡하고 동적인 환경에 적응")

# 실행
learning_methods_comparison()

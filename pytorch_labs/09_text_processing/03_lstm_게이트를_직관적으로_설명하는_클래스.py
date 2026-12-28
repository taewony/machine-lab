"""
학생 실습 파일
원본 노트북 셀: 88
실습 단위: LSTM 게이트를 직관적으로 설명하는 클래스

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
class LSTMGateExplainer:
    #LSTM 게이트를 직관적으로 설명하는 클래스

    def explain_gates(self, important_info, current_input, memory):
        print("LSTM 게이트 시스템 작동!")

        # 1. 망각 게이트: "뭘 잊을까?"
        forget_decision = self.forget_gate(memory, current_input)
        print(f"망각 게이트: '{forget_decision}' 정보를 잊겠다")

        # 2. 입력 게이트: "뭘 기억할까?"
        remember_decision = self.input_gate(current_input)
        print(f"입력 게이트: '{remember_decision}' 정보를 기억하겠다")

        # 3. 출력 게이트: "뭘 말할까?"
        output_decision = self.output_gate(memory, current_input)
        print(f"출력 게이트: '{output_decision}' 정보를 출력하겠다")

        return "게이트 시스템으로 스마트한 기억 관리 완료!"

    def forget_gate(self, memory, current):
        # 예시: 중요하지 않은 정보는 잊기
        if "날씨" in current or "점심" in current:
            return "일상적인 정보"
        return "중요 정보 유지"

    def input_gate(self, current):
        # 예시: 중요한 정보만 기억
        if "비밀번호" in current or "중요" in current:
            return "핵심 정보"
        return "일반 정보"

    def output_gate(self, memory, current):
        # 예시: 문맥에 맞는 정보만 출력
        if "금고" in current:
            return "비밀번호 관련 정보"
        return "일반 응답"

# 실제 작동 예시
explainer = LSTMGateExplainer()
result = explainer.explain_gates(
    important_info="비밀번호: 1234",
    current_input="금고를 열어라",
    memory=["날씨 정보", "점심 정보", "비밀번호 정보"]
)
print(f"\n결과: {result}")

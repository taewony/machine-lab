"""
학생 실습 파일
원본 노트북 셀: 120
실습 단위: 도전 03

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#도전 03

class Agent:
    def __init__(self, agent_id):
        self.id = agent_id
        # TODO: 상태(state), 정책(policy) 등을 초기화

    def choose_action(self, state):
        # TODO: 실제로는 ε-greedy, Q-Learning, Policy Gradient 등
        import random
        return random.choice(['C', 'D'])  # (죄수의 딜레마용 예시: 협력(C) or 배신(D))

    def update(self, state, action, reward, next_state):
        # TODO: 경험 기반으로 학습 로직 구현
        pass
class MultiAgentEnvironment:
    def __init__(self, num_agents=2):
        self.agents = [Agent(i) for i in range(num_agents)]

    def prisoner_dilemma(self):
        """죄수의 딜레마 게임"""
        # TODO: 2명의 에이전트가 협력 vs 배신 선택
        # 협력하면 둘 다 +3, 배신하면 +5/-1, 둘 다 배신하면 0
        pass

    def predator_prey(self):
        """포식자-피식자 게임"""
        # TODO: 한 에이전트는 사냥, 다른 에이전트는 도망
        pass

# 목표: 에이전트들이 균형점(내시 균형)을 찾아가는 과정 관찰
multi_env = MultiAgentEnvironment()

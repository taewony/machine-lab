"""
학생 실습 파일
원본 노트북 셀: 110
실습 단위: 강화학습의 핵심 요소를 게임으로 이해하기

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
class ReinforcementLearningDemo:
    #강화학습의 핵심 요소를 게임으로 이해하기

    def __init__(self):
        self.score = 0
        self.game_over = False

    def cartpole_example(self):
        #CartPole 게임으로 강화학습 이해하기
        print("CartPole 게임: 막대 쓰러뜨리지 않기!")

        while not self.game_over:
            # 상태(State): 현재 게임 상황
            state = {
                'pole_angle': 0.1,      # 막대 기울기
                'cart_position': 0.0,   # 카트 위치
                'pole_velocity': 0.02,  # 막대 회전 속도
                'cart_velocity': 0.1    # 카트 이동 속도
            }
            print(f"현재 상태: {state}")

            # 행동(Action): AI가 선택하는 행동
            action = self.choose_action(state)  # 왼쪽(-1) 또는 오른쪽(+1)
            print(f"선택한 행동: {'←왼쪽' if action == -1 else '→오른쪽'}")

            # 보상(Reward): 행동에 대한 평가
            reward = self.calculate_reward(state, action)
            print(f"받은 보상: {reward}")

            # 정책(Policy): 다음에 더 나은 선택하기
            self.update_policy(state, action, reward)
            print("전략 업데이트 완료!\n")

            # 게임 상태 업데이트
            self.score += reward
            if self.score < -100:  # 너무 많이 실패하면 게임 오버
                self.game_over = True

        print(f"최종 점수: {self.score}")

    def choose_action(self, state):
        #현재 상태에서 최선의 행동 선택 (ε-greedy)
        import random

        # 90% 확률로 최선의 행동, 10% 확률로 랜덤 탐험
        if random.random() < 0.9:
            # 막대가 오른쪽으로 기울면 오른쪽으로 이동
            return 1 if state['pole_angle'] > 0 else -1
        else:
            return random.choice([-1, 1])  # 탐험

    def calculate_reward(self, state, action):
        #행동에 대한 보상 계산
        # 막대가 쓰러지지 않으면 +1, 쓰러지면 -100
        if abs(state['pole_angle']) > 0.5:  # 막대가 많이 기울면
            return -100  # 큰 벌점
        else:
            return +1    # 작은 보상

    def update_policy(self, state, action, reward):
        #경험을 바탕으로 정책 개선
        # Q-Learning: Q(state, action) = Q + α[reward + γ*max(Q_next) - Q]
        learning_rate = 0.1
        discount_factor = 0.95

        print(f"   학습률: {learning_rate}")
        print(f"   할인율: {discount_factor}")
        print("   더 나은 전략으로 업데이트!")

# 실제 데모 실행
demo = ReinforcementLearningDemo()
demo.cartpole_example()

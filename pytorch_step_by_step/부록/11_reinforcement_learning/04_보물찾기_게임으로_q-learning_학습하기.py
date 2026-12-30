"""
학생 실습 파일
원본 노트북 셀: 112
실습 단위: 보물찾기 게임으로 Q-Learning 학습하기

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
import numpy as np
import matplotlib.pyplot as plt

class TreasureHuntQLearning:
    #보물찾기 게임으로 Q-Learning 학습하기

    def __init__(self):
        # 5x5 격자 세계 (0=빈공간, 1=벽, 2=보물, -1=함정)
        self.world = np.array([
            [0, 0, 0, 1, 0],
            [0, 1, 0, 1, 0],
            [0, 0, 0, 0, 0],
            [1, 0, 1, 0, 2],  # 2 = 보물!
            [-1, 0, 0, 0, 0]  # -1 = 함정!
        ])

        # Q-Table: 각 위치에서 각 행동의 가치
        # 행동: 0=상, 1=하, 2=좌, 3=우
        self.q_table = np.zeros((5, 5, 4))

        self.agent_pos = [0, 0]  # 에이전트 시작 위치

    def get_reward(self, pos):
        #위치에 따른 보상 계산
        x, y = pos
        if self.world[x, y] == 2:    # 보물
            return +100
        elif self.world[x, y] == -1: # 함정
            return -50
        elif self.world[x, y] == 1:  # 벽 (갈 수 없음)
            return -10
        else:                        # 빈 공간
            return -1  # 시간 비용

    def choose_action(self, pos, epsilon=0.1):
        #ε-greedy 정책으로 행동 선택
        x, y = pos

        if np.random.random() < epsilon:
            # 탐험: 랜덤 행동
            return np.random.randint(4)
        else:
            # 활용: 최고 Q값 행동
            return np.argmax(self.q_table[x, y])

    def move_agent(self, action):
        #에이전트 이동
        x, y = self.agent_pos

        # 행동에 따른 이동
        if action == 0 and x > 0:      # 상
            new_pos = [x-1, y]
        elif action == 1 and x < 4:    # 하
            new_pos = [x+1, y]
        elif action == 2 and y > 0:    # 좌
            new_pos = [x, y-1]
        elif action == 3 and y < 4:    # 우
            new_pos = [x, y+1]
        else:
            new_pos = [x, y]  # 경계에서는 이동 불가

        # 벽이면 이동하지 않음
        if self.world[new_pos[0], new_pos[1]] == 1:
            new_pos = [x, y]

        return new_pos

    def update_q_table(self, old_pos, action, new_pos, reward):
        #Q-Learning 업데이트
        # Q(s,a) = Q(s,a) + α[r + γ*max(Q(s',a')) - Q(s,a)]
        learning_rate = 0.1
        discount_factor = 0.9

        old_x, old_y = old_pos
        new_x, new_y = new_pos

        # 현재 Q값
        current_q = self.q_table[old_x, old_y, action]

        # 다음 상태의 최대 Q값
        max_next_q = np.max(self.q_table[new_x, new_y])

        # Q값 업데이트
        new_q = current_q + learning_rate * (
            reward + discount_factor * max_next_q - current_q
        )

        self.q_table[old_x, old_y, action] = new_q

        return new_q

    def train(self, episodes=1000):
        #Q-Learning 훈련
        print("보물찾기 Q-Learning 훈련 시작!")

        episode_rewards = []

        for episode in range(episodes):
            self.agent_pos = [0, 0]  # 시작 위치 초기화
            total_reward = 0
            steps = 0

            while steps < 100:  # 최대 100스텝
                # 현재 위치
                old_pos = self.agent_pos.copy()

                # 행동 선택
                action = self.choose_action(old_pos)

                # 행동 실행
                new_pos = self.move_agent(action)

                # 보상 계산
                reward = self.get_reward(new_pos)

                # Q-Table 업데이트
                new_q = self.update_q_table(old_pos, action, new_pos, reward)

                # 위치 업데이트
                self.agent_pos = new_pos
                total_reward += reward
                steps += 1

                # 종료 조건
                if reward == 100:  # 보물 발견!
                    print(f"Episode {episode}: 보물 발견! ({steps}스텝, 보상:{total_reward})")
                    break
                elif reward == -50:  # 함정에 빠짐
                    print(f"Episode {episode}: 함정에 빠짐 ({steps}스텝)")
                    break

            episode_rewards.append(total_reward)

            # 진행상황 출력
            if episode % 100 == 0:
                avg_reward = np.mean(episode_rewards[-100:])
                print(f" Episode {episode}: 평균 보상 = {avg_reward:.1f}")

        return episode_rewards

    def visualize_q_table(self):
        #Q-Table 시각화
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        actions = ['↑상', '↓하', '←좌', '→우']

        for i, (ax, action) in enumerate(zip(axes.flat, actions)):
            q_values = self.q_table[:, :, i]

            im = ax.imshow(q_values, cmap='RdYlBu', vmin=-50, vmax=100)
            ax.set_title(f'{action} 행동의 Q값')

            # 숫자 표시
            for x in range(5):
                for y in range(5):
                    ax.text(y, x, f'{q_values[x,y]:.1f}',
                           ha='center', va='center', fontsize=8)

            # 특별한 위치 표시
            for x in range(5):
                for y in range(5):
                    if self.world[x, y] == 2:  # 보물
                        ax.add_patch(plt.Rectangle((y-0.4, x-0.4), 0.8, 0.8,
                                                 fill=False, edgecolor='gold', linewidth=3))
                    elif self.world[x, y] == -1:  # 함정
                        ax.add_patch(plt.Rectangle((y-0.4, x-0.4), 0.8, 0.8,
                                                 fill=False, edgecolor='red', linewidth=3))

        plt.tight_layout()
        plt.show()

        print(" Q-Table 해석:")
        print("   파란색: 낮은 Q값 (피해야 할 행동)")
        print("   노란색: 보통 Q값")
        print("   빨간색: 높은 Q값 (좋은 행동)")
        print("   금색 테두리: 보물 위치")
        print("   빨간 테두리: 함정 위치")

    def show_optimal_path(self):
        #학습된 최적 경로 보여주기
        print("\n  학습된 최적 경로:")
        pos = [0, 0]
        path = [pos.copy()]

        for step in range(20):  # 최대 20스텝
            x, y = pos
            action = np.argmax(self.q_table[x, y])

            action_names = ['↑', '↓', '←', '→']
            print(f"Step {step+1}: 위치({x},{y}) → {action_names[action]} 행동")

            pos = self.move_agent(action)
            path.append(pos.copy())

            if self.get_reward(pos) == 100:
                print(f" {step+2}스텝 만에 보물 발견!")
                break

        return path

# 실제 Q-Learning 데모 실행
treasure_hunt = TreasureHuntQLearning()

print("Q-Learning 보물찾기 게임!")
print("목표: 에이전트가 보물을 찾도록 학습시키기")
print("규칙: 보물 +100점, 함정 -50점, 이동 -1점")

# 훈련 실행
rewards = treasure_hunt.train(episodes=500)

# 결과 시각화
treasure_hunt.visualize_q_table()
treasure_hunt.show_optimal_path()

# 학습 곡선 그리기
plt.figure(figsize=(10, 6))
plt.plot(rewards)
plt.title('Q-Learning 학습 진행 곡선')
plt.xlabel('Episode')
plt.ylabel('Total Reward')
plt.grid(True, alpha=0.3)
plt.show()

print("\n Q-Learning 완성!")
print("핵심: 시행착오를 통해 각 상황에서 최선의 행동을 학습!")

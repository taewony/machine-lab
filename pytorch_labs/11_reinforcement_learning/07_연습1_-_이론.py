"""
학생 실습 파일
원본 노트북 셀: 116
실습 단위: 연습1 - 이론

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#연습1 - 이론

#연습2 -이론

#연습3
'''
# Notebook command (run in terminal if needed): pip install numpy==1.23.5
import torch
import torch.nn as nn
import torch.optim as optim
import gym
import random

class PolicyNet(nn.Module):
    def __init__(self, state_size, action_size, hidden_dim=128):
        super(PolicyNet, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, action_size)

    def forward(self, state):
        x = torch.relu(self.fc1(state))
        return torch.softmax(self.fc2(x), dim=-1)

env = gym.make('CartPole-v1')
state_size = env.observation_space.shape[0]
action_size = env.action_space.n

policy_net = PolicyNet(state_size, action_size)
optimizer = optim.Adam(policy_net.parameters(), lr=0.01)

def select_action(state):
    state = torch.from_numpy(state).float().unsqueeze(0)
    probs = policy_net(state)
    action = torch.multinomial(probs, 1)
    return action.item(), torch.log(probs[0, action.item()])

def update_policy(episode_rewards, episode_log_probs, gamma=0.99):
    R = 0
    returns = []
    for r in episode_rewards[::-1]:
        R = r + gamma * R
        returns.insert(0, R)
    returns = torch.tensor(returns)
    returns = (returns - returns.mean()) / (returns.std() + 1e-8)
    loss = 0
    for log_prob, R in zip(episode_log_probs, returns):
        loss -= log_prob * R
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()

num_episodes = 500
for episode in range(num_episodes):
    state = env.reset()
    episode_rewards = []
    episode_log_probs = []
    done = False
    while not done:
        action, log_prob = select_action(state)
        next_state, reward, done, _ = env.step(action)
        episode_rewards.append(reward)
        episode_log_probs.append(log_prob)
        state = next_state
    loss = update_policy(episode_rewards, episode_log_probs)
    if episode % 50 == 0:
        total_reward = sum(episode_rewards)
        print(f"Episode {episode}, Total Reward: {total_reward}, Loss: {loss:.3f}")
env.close()
'''
#연습4 - 이론

#연습5
import numpy as np

def epsilon_by_episode(episode, eps_start=1.0, eps_end=0.01, decay_rate=0.995):
    return max(eps_end, eps_start * (decay_rate ** episode))

# 예시: 100 에피소드 동안 ε 값 변화 출력
episodes = np.arange(0, 100)
eps_values = [epsilon_by_episode(ep) for ep in episodes]

import matplotlib.pyplot as plt
plt.plot(episodes, eps_values)
plt.xlabel('Episode')
plt.ylabel('Epsilon')
plt.title('Epsilon Decay over Episodes')
plt.show()

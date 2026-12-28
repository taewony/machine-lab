"""
학생 실습 파일
원본 노트북 셀: 104
실습 단위: 연습1 -이론내용

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#연습1 -이론내용
#연습2
import torch
import torch.nn as nn

# 간단한 RNN 모델 정의 (임베딩 + RNN)
class SimpleRNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim):
        super(SimpleRNN, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.rnn = nn.RNN(embedding_dim, hidden_dim, batch_first=True)

    def forward(self, x):
        # x: [batch_size, seq_length]
        embedded = self.embedding(x)  # [batch_size, seq_length, embedding_dim]
        output, hidden = self.rnn(embedded)  # hidden: [1, batch_size, hidden_dim]
        return hidden[-1]  # [batch_size, hidden_dim]

# 하이퍼파라미터 설정
vocab_size = 1000   # 예시 어휘 크기
embedding_dim = 50
hidden_dim = 64

# 모델 인스턴스 생성 및 테스트
model = SimpleRNN(vocab_size, embedding_dim, hidden_dim)
sample_input = torch.randint(0, vocab_size, (32, 10))  # 배치 크기 32, 시퀀스 길이 10
output = model(sample_input)
print("최종 은닉 상태 출력 shape:", output.shape)  # 예상: [32, 64]


#연습3 - 이론 내용

#연습4
import matplotlib.pyplot as plt

# 가상의 학습 기록 (실제 학습 시 history 객체 활용)
epochs = [1, 2, 3, 4, 5]
train_loss = [1.2, 0.9, 0.7, 0.6, 0.5]
valid_loss = [1.3, 1.0, 0.8, 0.7, 0.7]
train_acc = [70, 75, 80, 85, 88]
valid_acc = [68, 73, 78, 82, 80]

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(epochs, train_loss, marker='o', label='훈련 손실')
plt.plot(epochs, valid_loss, marker='o', label='검증 손실')
plt.xlabel('에포크')
plt.ylabel('손실')
plt.title('훈련 및 검증 손실 변화')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epochs, train_acc, marker='o', label='훈련 정확도', color='blue')
plt.plot(epochs, valid_acc, marker='o', label='검증 정확도', color='green')
plt.xlabel('에포크')
plt.ylabel('정확도 (%)')
plt.title('훈련 및 검증 정확도 변화')
plt.legend()

plt.show()

#연습5- 이론

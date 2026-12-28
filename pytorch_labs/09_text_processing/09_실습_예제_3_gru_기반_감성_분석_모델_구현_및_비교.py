"""
학생 실습 파일
원본 노트북 셀: 95
실습 단위: 실습 예제 3: GRU 기반 감성 분석 모델 구현 및 비교

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#실습 예제 3: GRU 기반 감성 분석 모델 구현 및 비교
import torch.nn as nn  # Import the 'nn' module from PyTorch
from torch.nn import GRU
import torch
from torch.nn.utils.rnn import pad_sequence

class SentimentGRU(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim, n_layers=1, dropout=0.5):
        super(SentimentGRU, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.gru = GRU(embedding_dim, hidden_dim, num_layers=n_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        embedded = self.dropout(self.embedding(x))
        gru_out, hidden = self.gru(embedded)
        final_feature = hidden[-1]
        output = self.fc(final_feature)
        return output

# 하이퍼파라미터 설정 (변수들을 정의)
vocab_size = 5000  # 예시
embedding_dim = 100
hidden_dim = 128
output_dim = 2

# 데이터 준비 (IMDb 예시) - Moved inside the code block for GRU
x_train_seq = [torch.tensor([1, 5, 23, 67, 89, 34]), torch.tensor([45, 78, 12, 34]),
               torch.tensor([1, 5, 23, 67]), torch.tensor([45, 78, 12, 34, 90])]
y_train = torch.tensor([1, 0, 1, 0])

# 패딩: 시퀀스 길이를 동일하게 맞춘다.
x_train = pad_sequence(x_train_seq, batch_first=True, padding_value=0)
print(f"패딩된 입력 데이터 shape: {x_train.shape}")  # 예: [4, 최대 시퀀스 길이]


model_gru = SentimentGRU(vocab_size, embedding_dim, hidden_dim, output_dim, n_layers=1, dropout=0.3)
optimizer_gru = torch.optim.Adam(model_gru.parameters(), lr=0.001)

# GRU 모델 학습 (간단 예시)
num_epochs = 5
for epoch in range(num_epochs):
    model_gru.train()
    optimizer_gru.zero_grad()
    outputs = model_gru(x_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer_gru.step()
    print(f"GRU Epoch {epoch+1}, Loss: {loss.item():.4f}")

# GRU 모델 평가
model_gru.eval()
with torch.no_grad():
    outputs = model_gru(x_train)
    _, predicted = torch.max(outputs, 1)
    correct = (predicted == y_train).sum().item()
    acc = 100 * correct / y_train.size(0)
print(f"GRU 모델 정확도: {acc:.2f}%")

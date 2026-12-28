"""
학생 실습 파일
원본 노트북 셀: 92
실습 단위: LSTM 모델 구성

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#LSTM 모델 구성
import torch.nn as nn

class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim, n_layers=1, dropout=0.5):
        super(SentimentLSTM, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=n_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [batch_size, seq_length]
        embedded = self.dropout(self.embedding(x))  # [batch_size, seq_length, embedding_dim]
        lstm_out, (hidden, cell) = self.lstm(embedded)
        final_feature = hidden[-1]  # 마지막 레이어의 마지막 hidden state, shape: [batch_size, hidden_dim]
        output = self.fc(final_feature)  # [batch_size, output_dim]
        return output

# 하이퍼파라미터 설정
vocab_size = 5000  # 예시
embedding_dim = 100
hidden_dim = 128
output_dim = 2

model_lstm = SentimentLSTM(vocab_size, embedding_dim, hidden_dim, output_dim, n_layers=2, dropout=0.3)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model_lstm.parameters(), lr=0.001)
print(model_lstm)

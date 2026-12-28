"""
학생 실습 파일
원본 노트북 셀: 99
실습 단위: 실습 예제 5: 한영 기계 번역 모델 (PyTorch 기반 seq2seq)

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#실습 예제 5: 한영 기계 번역 모델 (PyTorch 기반 seq2seq)
import torch
import torch.nn as nn
import torch.optim as optim

# 간단한 인코더 정의
class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hidden_dim, n_layers=1):
        super(Encoder, self).__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, n_layers, batch_first=True)

    def forward(self, src):
        # src: [batch_size, src_len]
        embedded = self.embedding(src)  # [batch_size, src_len, emb_dim]
        outputs, (hidden, cell) = self.lstm(embedded)
        return outputs, (hidden, cell)

# 간단한 디코더 정의
class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hidden_dim, n_layers=1):
        super(Decoder, self).__init__()
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, n_layers, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def forward(self, trg, hidden, cell):
        # trg: [batch_size] (한 시점의 단어 인덱스)
        trg = trg.unsqueeze(1)  # [batch_size, 1]
        embedded = self.embedding(trg)  # [batch_size, 1, emb_dim]
        output, (hidden, cell) = self.lstm(embedded, (hidden, cell))
        prediction = self.fc_out(output.squeeze(1))  # [batch_size, output_dim]
        return prediction, hidden, cell

# 간단한 Seq2Seq 모델 정의
class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super(Seq2Seq, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        batch_size = src.size(0)
        trg_len = trg.size(1)
        output_dim = self.decoder.fc_out.out_features
        outputs = torch.zeros(batch_size, trg_len, output_dim).to(self.device)
        enc_outputs, (hidden, cell) = self.encoder(src)
        input = trg[:, 0]  # 시작 토큰
        for t in range(1, trg_len):
            output, hidden, cell = self.decoder(input, hidden, cell)
            outputs[:, t, :] = output
            teacher_force = torch.rand(1).item() < teacher_forcing_ratio
            top1 = output.argmax(1)
            input = trg[:, t] if teacher_force else top1
        return outputs

# 하이퍼파라미터 설정 (예시)
SRC_VOCAB_SIZE = 5000  # 한국어 어휘 크기
TRG_VOCAB_SIZE = 5000  # 영어 어휘 크기
EMB_DIM = 256
HIDDEN_DIM = 512
N_LAYERS = 1
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

encoder = Encoder(SRC_VOCAB_SIZE, EMB_DIM, HIDDEN_DIM, N_LAYERS)
decoder = Decoder(TRG_VOCAB_SIZE, EMB_DIM, HIDDEN_DIM, N_LAYERS)
model_seq2seq = Seq2Seq(encoder, decoder, device).to(device)
optimizer_seq2seq = optim.Adam(model_seq2seq.parameters(), lr=0.001)
criterion_seq2seq = nn.CrossEntropyLoss(ignore_index=0)  # 패딩 인덱스 무시

# 간단한 예시 데이터 (각각 단어 인덱스의 시퀀스)
src_example = torch.randint(1, SRC_VOCAB_SIZE, (32, 10)).to(device)  # 배치 크기 32, 길이 10
trg_example = torch.randint(1, TRG_VOCAB_SIZE, (32, 12)).to(device)  # 배치 크기 32, 길이 12
# 학습 예시 (에포크 1회만 진행)
model_seq2seq.train()
optimizer_seq2seq.zero_grad()
output_seq = model_seq2seq(src_example, trg_example)
# 출력: [batch_size, trg_len, TRG_VOCAB_SIZE]
output_dim = output_seq.shape[-1]
output_seq = output_seq[:, 1:, :].reshape(-1, output_dim)  # 첫 토큰 제외 후 flatten
trg_seq = trg_example[:, 1:].reshape(-1)
loss_seq = criterion_seq2seq(output_seq, trg_seq)
loss_seq.backward()
optimizer_seq2seq.step()
print(f"Seq2Seq 모델 학습 예시 손실: {loss_seq.item():.4f}")

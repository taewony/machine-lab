"""
08_transformer / 03_seq2seq_lstm_and_transformer.py
원본 참고 / Original: 09_text_processing/13_실습_예제_5_한영_기계_번역_모델_pytorch_기반_seq2seq.py,
                     07_transformer/예제 7.02~7.08 트랜스포머 모델 번역 결과.ipynb

수정 사항 / Modern API Note:
- 원본 7.02~7.08의 `torchtext`(Multi30k)는 공식 지원이 중단되어 PyTorch 2.x/Python 3.12에서
  설치가 어렵습니다. 따라서 모델 아키텍처(LSTM Seq2Seq & nn.Transformer Seq2Seq), 마스크 생성,
  greedy decoding을 모두 외부 의존성 없이 바로 검증 가능하도록 재구성했습니다.

실행 / Run (외부 패키지 불필요 / Zero extra deps):
  uv run --no-sync python torch_lab/pytorch_step_by_step/08_transformer/03_seq2seq_lstm_and_transformer.py
"""

import math
import torch
from torch import nn, optim


# ------------------------------------------------------------------
# Part 1: LSTM Encoder-Decoder Seq2Seq (09_text_processing/13)
# ------------------------------------------------------------------
class LSTMEncoder(nn.Module):
    def __init__(self, input_dim: int, emb_dim: int, hidden_dim: int, n_layers: int = 1):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, n_layers, batch_first=True)

    def forward(self, src: torch.Tensor):
        return self.lstm(self.embedding(src))


class LSTMDecoder(nn.Module):
    def __init__(self, output_dim: int, emb_dim: int, hidden_dim: int, n_layers: int = 1):
        super().__init__()
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, n_layers, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def forward(self, trg_step: torch.Tensor, hidden: torch.Tensor, cell: torch.Tensor):
        emb = self.embedding(trg_step.unsqueeze(1))
        out, (hidden, cell) = self.lstm(emb, (hidden, cell))
        return self.fc_out(out.squeeze(1)), hidden, cell


class LSTMSeq2Seq(nn.Module):
    def __init__(self, encoder: LSTMEncoder, decoder: LSTMDecoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, src: torch.Tensor, trg: torch.Tensor, teacher_forcing_ratio: float = 0.5) -> torch.Tensor:
        batch_size, trg_len = src.size(0), trg.size(1)
        vocab_size = self.decoder.fc_out.out_features
        outputs = torch.zeros(batch_size, trg_len, vocab_size, device=src.device)
        _, (hidden, cell) = self.encoder(src)

        cur = trg[:, 0]
        for t in range(1, trg_len):
            pred, hidden, cell = self.decoder(cur, hidden, cell)
            outputs[:, t, :] = pred
            use_tf = torch.rand(1).item() < teacher_forcing_ratio
            cur = trg[:, t] if use_tf else pred.argmax(dim=1)
        return outputs


# ------------------------------------------------------------------
# Part 2: Transformer Seq2Seq (예제 7.02~7.08)
# ------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(pos * div)
        pe[:, 0, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[: x.size(0)])


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, emb_size: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_size)
        self.emb_size = emb_size

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.embedding(tokens.long()) * math.sqrt(self.emb_size)


class Seq2SeqTransformer(nn.Module):
    def __init__(
        self,
        num_encoder_layers: int,
        num_decoder_layers: int,
        emb_size: int,
        nhead: int,
        src_vocab_size: int,
        tgt_vocab_size: int,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_len: int = 512,
    ):
        super().__init__()
        self.src_tok_emb = TokenEmbedding(src_vocab_size, emb_size)
        self.tgt_tok_emb = TokenEmbedding(tgt_vocab_size, emb_size)
        self.pos_enc = PositionalEncoding(emb_size, max_len=max_len, dropout=dropout)
        self.transformer = nn.Transformer(
            d_model=emb_size,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        self.generator = nn.Linear(emb_size, tgt_vocab_size)

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: torch.Tensor,
        tgt_mask: torch.Tensor,
        src_padding_mask: torch.Tensor,
        tgt_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        src_emb = self.pos_enc(self.src_tok_emb(src))
        tgt_emb = self.pos_enc(self.tgt_tok_emb(tgt))
        outs = self.transformer(
            src=src_emb,
            tgt=tgt_emb,
            src_mask=src_mask,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_padding_mask,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=src_padding_mask,
        )
        return self.generator(outs)

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        return self.transformer.encoder(self.pos_enc(self.src_tok_emb(src)), src_mask)

    def decode(self, tgt: torch.Tensor, memory: torch.Tensor, tgt_mask: torch.Tensor) -> torch.Tensor:
        return self.transformer.decoder(self.pos_enc(self.tgt_tok_emb(tgt)), memory, tgt_mask)


def create_masks(src: torch.Tensor, tgt: torch.Tensor, pad_idx: int = 1):
    device = src.device
    src_len, tgt_len = src.size(0), tgt.size(0)
    tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_len, device=device)
    src_mask = torch.zeros((src_len, src_len), dtype=torch.bool, device=device)
    src_pad = (src == pad_idx).transpose(0, 1)
    tgt_pad = (tgt == pad_idx).transpose(0, 1)
    return src_mask, tgt_mask, src_pad, tgt_pad


def greedy_decode(
    model: Seq2SeqTransformer, src: torch.Tensor, max_len: int, bos_idx: int = 2, eos_idx: int = 3
) -> torch.Tensor:
    model.eval()
    device = src.device
    src_mask = torch.zeros((src.size(0), src.size(0)), dtype=torch.bool, device=device)
    memory = model.encode(src, src_mask)
    ys = torch.full((1, 1), bos_idx, dtype=torch.long, device=device)
    for _ in range(max_len - 1):
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(ys.size(0), device=device)
        out = model.decode(ys, memory, tgt_mask)
        next_word = int(model.generator(out[-1]).argmax(dim=-1).item())
        ys = torch.cat([ys, torch.tensor([[next_word]], dtype=torch.long, device=device)], dim=0)
        if next_word == eos_idx:
            break
    return ys.squeeze(1)


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=== 1. LSTM Seq2Seq Smoke Test ===")
    lstm_model = LSTMSeq2Seq(LSTMEncoder(500, 64, 128), LSTMDecoder(500, 64, 128)).to(device)
    src = torch.randint(1, 500, (8, 10), device=device)
    trg = torch.randint(1, 500, (8, 12), device=device)
    out = lstm_model(src, trg)
    loss = nn.CrossEntropyLoss(ignore_index=0)(out[:, 1:].reshape(-1, 500), trg[:, 1:].reshape(-1))
    print(f"  output={tuple(out.shape)} | initial loss={loss.item():.4f}")

    print("\n=== 2. Transformer Seq2Seq Step & Greedy Decode ===")
    tf_model = Seq2SeqTransformer(2, 2, emb_size=64, nhead=4, src_vocab_size=200, tgt_vocab_size=200, dim_feedforward=128).to(device)
    src_t = torch.randint(4, 200, (10, 4), device=device)  # (S, N)
    tgt_t = torch.randint(4, 200, (12, 4), device=device)  # (T, N)
    tgt_in, tgt_out = tgt_t[:-1], tgt_t[1:]
    masks = create_masks(src_t, tgt_in, pad_idx=1)
    logits = tf_model(src_t, tgt_in, *masks)
    tf_loss = nn.CrossEntropyLoss(ignore_index=1)(logits.reshape(-1, 200), tgt_out.reshape(-1))
    opt = optim.Adam(tf_model.parameters(), lr=1e-3)
    opt.zero_grad()
    tf_loss.backward()
    opt.step()
    decoded = greedy_decode(tf_model, src_t[:, :1], max_len=10)
    print(f"  logits={tuple(logits.shape)} | loss={tf_loss.item():.4f} | greedy tokens={decoded.tolist()}")


if __name__ == "__main__":
    main()

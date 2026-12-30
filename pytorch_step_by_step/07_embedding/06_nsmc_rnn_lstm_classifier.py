"""
07_embedding / 06_nsmc_rnn_lstm_classifier.py
원본 참고 / Original: 06_Embedding/예제 6.20~6.27 문장 분류 모델 실습.ipynb,
                     예제 6.28~6.30 Word2Vec 모델을 활용한 문장 분류 모델 실습.ipynb
병합 / Merged:
- 두 노트북의 중복 DataLoader/학습 코드를 text_utils.py로 통합.
- `--use-word2vec` 옵션으로 랜덤 임베딩 vs 사전 학습 Word2Vec 임베딩을 전환할 수 있습니다.

필요 패키지 / Required packages:
  uv pip install Korpora konlpy gensim

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/07_embedding/06_nsmc_rnn_lstm_classifier.py --model-type lstm
  uv run --no-sync python torch_lab/pytorch_step_by_step/07_embedding/06_nsmc_rnn_lstm_classifier.py --use-word2vec
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn, optim

from text_utils import (
    eval_binary,
    load_nsmc_dataloaders,
    load_word2vec_matrix,
    train_binary_epoch,
)

MODEL_DIR = Path(__file__).resolve().parent.parent / "outputs" / "models"


class SentenceClassifier(nn.Module):
    def __init__(
        self,
        n_vocab: int,
        hidden_dim: int,
        embedding_dim: int,
        n_layers: int,
        dropout: float = 0.5,
        bidirectional: bool = True,
        model_type: str = "lstm",
        pretrained_embedding: np.ndarray | None = None,
    ):
        super().__init__()
        if pretrained_embedding is not None:
            self.embedding = nn.Embedding.from_pretrained(
                torch.tensor(pretrained_embedding, dtype=torch.float32),
                freeze=False,
                padding_idx=0,
            )
        else:
            self.embedding = nn.Embedding(n_vocab, embedding_dim, padding_idx=0)

        rnn_dropout = dropout if n_layers > 1 else 0.0
        rnn_cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[model_type]
        self.rnn = rnn_cls(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            bidirectional=bidirectional,
            dropout=rnn_dropout,
            batch_first=True,
        )
        feat_dim = hidden_dim * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(feat_dim, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        embeddings = self.embedding(inputs)
        output, _ = self.rnn(embeddings)
        last_output = self.dropout(output[:, -1, :])
        return self.classifier(last_output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-type", choices=["rnn", "lstm", "gru"], default="lstm")
    parser.add_argument("--use-word2vec", action="store_true")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    train_loader, test_loader, vocab, token_to_id, id_to_token = load_nsmc_dataloaders()
    embedding_dim = 128
    init_emb = None
    if args.use_word2vec:
        init_emb = load_word2vec_matrix(MODEL_DIR / "word2vec.model", id_to_token, embedding_dim)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SentenceClassifier(
        n_vocab=len(token_to_id),
        hidden_dim=64,
        embedding_dim=embedding_dim,
        n_layers=2,
        model_type=args.model_type,
        pretrained_embedding=init_emb,
    ).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.RMSprop(model.parameters(), lr=0.001)

    for epoch in range(1, args.epochs + 1):
        tr_loss = train_binary_epoch(model, train_loader, criterion, optimizer, device, interval=500)
        va_loss, va_acc = eval_binary(model, test_loader, criterion, device)
        print(f"Epoch {epoch}/{args.epochs} | Train Loss: {tr_loss:.4f} | Val Loss: {va_loss:.4f} | Val Acc: {va_acc:.4f}")


if __name__ == "__main__":
    main()

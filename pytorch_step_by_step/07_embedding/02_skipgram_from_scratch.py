"""
07_embedding / 02_skipgram_from_scratch.py
원본 참고 / Original: 06_Embedding/예제 6.03~6.12 Skip-gram 모델 실습.ipynb
수정 사항 / Fix:
- build_vocab()의 special_tokens 리스트 직접 변경 버그 수정.
- 코사인 유사도 0 나눗셈 방지(eps=1e-8) 및 loss.item() 누적으로 그래프 메모리 누수 방지.

필요 패키지 / Required packages:
  uv pip install Korpora konlpy

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/07_embedding/02_skipgram_from_scratch.py
"""

import numpy as np
from numpy.linalg import norm
import pandas as pd
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

from text_utils import build_vocab


class VanillaSkipgram(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embedding_dim)
        self.linear = nn.Linear(in_features=embedding_dim, out_features=vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.linear(self.embedding(input_ids))


def get_word_pairs(tokens: list[list[str]], window_size: int = 2) -> list[tuple[str, str]]:
    pairs = []
    for sent in tokens:
        length = len(sent)
        for idx, center in enumerate(sent):
            start = max(0, idx - window_size)
            end = min(length, idx + window_size + 1)
            for ctx in sent[start:idx] + sent[idx + 1 : end]:
                pairs.append((center, ctx))
    return pairs


def cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    denom = norm(matrix, axis=1) * norm(query) + 1e-8
    return np.dot(matrix, query) / denom


def main() -> None:
    from Korpora import Korpora  # type: ignore
    from konlpy.tag import Okt  # type: ignore

    corpus = Korpora.load("nsmc")
    df = pd.DataFrame(corpus.test)
    tokenizer = Okt()
    tokens = [tokenizer.morphs(review) for review in df.text]

    vocab, token_to_id, id_to_token = build_vocab(tokens, n_vocab=5000, special_tokens=("<unk>",))
    unk_id = token_to_id["<unk>"]

    word_pairs = get_word_pairs(tokens, window_size=2)
    index_pairs = torch.tensor(
        [(token_to_id.get(c, unk_id), token_to_id.get(ctx, unk_id)) for c, ctx in word_pairs],
        dtype=torch.long,
    )
    dataset = TensorDataset(index_pairs[:, 0], index_pairs[:, 1])
    loader = DataLoader(dataset, batch_size=256, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VanillaSkipgram(vocab_size=len(vocab), embedding_dim=128).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1)

    for epoch in range(10):
        total = 0.0
        for input_ids, target_ids in loader:
            input_ids, target_ids = input_ids.to(device), target_ids.to(device)
            loss = criterion(model(input_ids), target_ids)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"Epoch {epoch+1:2d} | Cost: {total / len(loader):.4f}")

    emb_matrix = model.embedding.weight.detach().cpu().numpy()
    target_idx = min(30, len(vocab) - 1)
    token = vocab[target_idx]
    scores = cosine_similarity(emb_matrix[target_idx], emb_matrix)
    top_idxs = [i for i in scores.argsort()[::-1] if i != target_idx][:5]

    print(f"\n'{token}'와 가장 유사한 5개 단어:")
    for i in top_idxs:
        print(f"  {id_to_token[i]} - 유사도: {scores[i]:.4f}")


if __name__ == "__main__":
    main()

"""
07_embedding / text_utils.py
공통 텍스트 전처리·임베딩·학습 유틸리티 (06_Embedding 중복 코드 통합).
"""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset


def build_vocab(
    corpus_tokens: list[list[str]],
    n_vocab: int = 5000,
    special_tokens: tuple[str, ...] = ("<pad>", "<unk>"),
) -> tuple[list[str], dict[str, int], dict[int, str]]:
    """원본의 special_tokens 리스트 직접 변경(in-place mutation) 버그 수정."""
    counter: Counter[str] = Counter()
    for tokens in corpus_tokens:
        counter.update(tokens)
    vocab = list(special_tokens) + [tok for tok, _ in counter.most_common(n_vocab)]
    token_to_id = {tok: idx for idx, tok in enumerate(vocab)}
    id_to_token = {idx: tok for idx, tok in enumerate(vocab)}
    return vocab, token_to_id, id_to_token


def pad_sequences(sequences: list[list[int]], max_length: int, pad_value: int = 0) -> np.ndarray:
    result = []
    for seq in sequences:
        seq = seq[:max_length]
        result.append(seq + [pad_value] * (max_length - len(seq)))
    return np.asarray(result, dtype=np.int64)


def load_nsmc_dataloaders(
    max_length: int = 32,
    n_vocab: int = 5000,
    batch_size: int = 16,
    random_state: int = 42,
) -> tuple[DataLoader, DataLoader, list[str], dict[str, int], dict[int, str]]:
    from Korpora import Korpora  # type: ignore
    from konlpy.tag import Okt  # type: ignore

    corpus = Korpora.load("nsmc")
    df = pd.DataFrame(corpus.test)
    train_df = df.sample(frac=0.9, random_state=random_state)
    test_df = df.drop(train_df.index)

    tokenizer = Okt()
    train_tokens = [tokenizer.morphs(text) for text in train_df.text]
    test_tokens = [tokenizer.morphs(text) for text in test_df.text]

    vocab, token_to_id, id_to_token = build_vocab(train_tokens, n_vocab=n_vocab)
    unk_id = token_to_id["<unk>"]
    pad_id = token_to_id["<pad>"]

    train_ids = pad_sequences([[token_to_id.get(t, unk_id) for t in s] for s in train_tokens], max_length, pad_id)
    test_ids = pad_sequences([[token_to_id.get(t, unk_id) for t in s] for s in test_tokens], max_length, pad_id)

    train_ds = TensorDataset(
        torch.tensor(train_ids, dtype=torch.long),
        torch.tensor(train_df.label.values, dtype=torch.float32),
    )
    test_ds = TensorDataset(
        torch.tensor(test_ids, dtype=torch.long),
        torch.tensor(test_df.label.values, dtype=torch.float32),
    )
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False),
        vocab,
        token_to_id,
        id_to_token,
    )


def load_word2vec_matrix(
    model_path: Path,
    id_to_token: dict[int, str],
    embedding_dim: int = 128,
) -> np.ndarray:
    """Word2Vec 가중치 로드 (원본의 OOV KeyError 버그 수정)."""
    from gensim.models import Word2Vec  # type: ignore

    w2v = Word2Vec.load(str(model_path))
    matrix = np.zeros((len(id_to_token), embedding_dim), dtype=np.float32)
    for idx, token in id_to_token.items():
        if token not in ("<pad>", "<unk>") and token in w2v.wv:
            matrix[idx] = w2v.wv[token]
    return matrix


def train_binary_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    interval: int = 500,
) -> float:
    model.train()
    losses: list[float] = []
    for step, (input_ids, labels) in enumerate(loader):
        input_ids = input_ids.to(device)
        labels = labels.to(device).unsqueeze(1)
        loss = criterion(model(input_ids), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if interval > 0 and step % interval == 0:
            print(f"  step {step:5d} | avg train loss: {np.mean(losses):.4f}")
    return float(np.mean(losses))


def eval_binary(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    losses: list[float] = []
    corrects: list[bool] = []
    with torch.no_grad():
        for input_ids, labels in loader:
            input_ids = input_ids.to(device)
            labels = labels.to(device).unsqueeze(1)
            logits = model(input_ids)
            losses.append(criterion(logits, labels).item())
            preds = (torch.sigmoid(logits) > 0.5).float()
            corrects.extend(torch.eq(preds, labels).cpu().numpy().ravel().tolist())
    return float(np.mean(losses)), float(np.mean(corrects))

"""
08_transformer / hf_utils.py
공통 Hugging Face 학습·평가·모델 트리 출력 유틸리티 (예제 7.15~7.30 중복 제거).
"""

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, TensorDataset


def print_model_tree(model: nn.Module, max_depth: int = 3) -> None:
    def _walk(module: nn.Module, prefix: str, depth: int) -> None:
        if depth > max_depth:
            return
        for name, child in module.named_children():
            print(f"{prefix}└ {name} ({child.__class__.__name__})")
            _walk(child, prefix + "│  ", depth + 1)

    _walk(model, "", 1)


def split_dataframe(
    df: pd.DataFrame,
    train_ratio: float = 0.6,
    valid_ratio: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """np.split(df, ...) 대신 최신 pandas/numpy 호환 iloc 슬라이싱 사용."""
    shuffled = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    n = len(shuffled)
    i1 = int(n * train_ratio)
    i2 = int(n * (train_ratio + valid_ratio))
    return shuffled.iloc[:i1], shuffled.iloc[i1:i2], shuffled.iloc[i2:]


def make_cls_dataset(data: pd.DataFrame, tokenizer, device: torch.device) -> TensorDataset:
    tokenized = tokenizer(
        text=data.text.tolist(),
        padding="longest",
        truncation=True,
        return_tensors="pt",
    )
    return TensorDataset(
        tokenized["input_ids"].to(device),
        tokenized["attention_mask"].to(device),
        torch.tensor(data.label.values, dtype=torch.long, device=device),
    )


def make_dataloader(dataset: TensorDataset, batch_size: int, shuffle: bool) -> DataLoader:
    sampler = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
    return DataLoader(dataset, sampler=sampler, batch_size=batch_size)


def train_seq_cls_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    dataloader: DataLoader,
) -> float:
    model.train()
    total_loss = 0.0
    for input_ids, attention_mask, labels in dataloader:
        loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)


def eval_seq_cls_epoch(model: nn.Module, dataloader: DataLoader) -> tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss, total_correct, total_items = 0.0, 0, 0
    with torch.no_grad():
        for input_ids, attention_mask, labels in dataloader:
            logits = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).logits
            total_loss += criterion(logits, labels).item()
            total_correct += (logits.argmax(dim=1) == labels).sum().item()
            total_items += labels.size(0)
    return total_loss / len(dataloader), total_correct / max(total_items, 1)

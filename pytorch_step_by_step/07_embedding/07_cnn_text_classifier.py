"""
07_embedding / 07_cnn_text_classifier.py
원본 참고 / Original: 06_Embedding/예제 6.31 합성곱 모델.ipynb,
                     예제 6.32~6.33 합성곱 신경망 분류 모델 실습.ipynb
수정 사항 / Fix:
- 예제 6.31: `torch.flatten(x)` -> `torch.flatten(x, 1)` (배치 차원 보존 버그 수정).
- 예제 6.32~6.33: Conv1d 출력 길이 `max_length - size + 1`에 맞게 MaxPool1d 커널 수정
  (원본의 `max_length - size - 1`은 출력 길이를 3으로 남겨 squeeze 버그 발생).

필요 패키지 / Required packages:
  uv pip install Korpora konlpy gensim

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/07_embedding/07_cnn_text_classifier.py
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


class SimpleImageCNN(nn.Module):
    """예제 6.31: 입력 크기 (N, 3, 256, 256) 가정."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.fc = nn.Linear(32 * 32 * 32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


class TextCNNClassifier(nn.Module):
    def __init__(
        self,
        pretrained_embedding: np.ndarray,
        filter_sizes: list[int],
        max_length: int,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(
            torch.tensor(pretrained_embedding, dtype=torch.float32),
            freeze=False,
            padding_idx=0,
        )
        embedding_dim = self.embedding.weight.shape[1]

        self.conv_filters = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(in_channels=embedding_dim, out_channels=1, kernel_size=size),
                    nn.ReLU(),
                    # 수정됨: Conv1d 출력 길이 = max_length - size + 1
                    nn.MaxPool1d(kernel_size=max_length - size + 1),
                )
                for size in filter_sizes
            ]
        )
        out_dim = len(filter_sizes)
        self.pre_classifier = nn.Linear(out_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(out_dim, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(inputs).permute(0, 2, 1)  # (N, E, L)
        pooled = [conv(emb).squeeze(-1) for conv in self.conv_filters]
        concat = torch.cat(pooled, dim=1)
        return self.classifier(self.dropout(self.pre_classifier(concat)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--shape-demo-only", action="store_true", help="Run only SimpleImageCNN shape check")
    args = parser.parse_args()

    dummy = torch.randn(2, 3, 256, 256)
    print(f"SimpleImageCNN shape check: {tuple(dummy.shape)} -> {tuple(SimpleImageCNN()(dummy).shape)}")
    if args.shape_demo_only:
        return

    max_length = 32
    train_loader, test_loader, _, _, id_to_token = load_nsmc_dataloaders(max_length=max_length)
    init_emb = load_word2vec_matrix(MODEL_DIR / "word2vec.model", id_to_token, embedding_dim=128)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TextCNNClassifier(
        pretrained_embedding=init_emb,
        filter_sizes=[3, 3, 4, 4, 5, 5],
        max_length=max_length,
    ).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.RMSprop(model.parameters(), lr=0.001)

    for epoch in range(1, args.epochs + 1):
        tr_loss = train_binary_epoch(model, train_loader, criterion, optimizer, device, interval=500)
        va_loss, va_acc = eval_binary(model, test_loader, criterion, device)
        print(f"Epoch {epoch}/{args.epochs} | Train Loss: {tr_loss:.4f} | Val Loss: {va_loss:.4f} | Val Acc: {va_acc:.4f}")


if __name__ == "__main__":
    main()

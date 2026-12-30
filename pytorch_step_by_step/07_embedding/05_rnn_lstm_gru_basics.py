"""
07_embedding / 05_rnn_lstm_gru_basics.py
원본 참고 / Original: 06_Embedding/예제 6.18 양방향 다층 신경망.ipynb,
                     예제 6.19 양방향 다층 장단기 메모리.ipynb,
                     09_text_processing/03~09, 15, 17(연습2)
수정 사항 / Fix:
- 원본 09_text_processing/09번 GRU 파일의 `NameError: criterion is not defined` 수정.
- 원본 6.18의 변수명 오타(`ouput_size`) 수정.
- nn.RNN/LSTM/GRU에서 num_layers=1일 때 dropout 경고 방지.

실행 / Run (외부 패키지 불필요 / Zero extra deps):
  uv run --no-sync python torch_lab/pytorch_step_by_step/07_embedding/05_rnn_lstm_gru_basics.py --no-show
"""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import torch
from torch import nn, optim
from torch.nn.utils.rnn import pad_sequence

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


class SentimentSeqModel(nn.Module):
    """LSTM / GRU / RNN 공통 감성 분류 구조 (원본 SentimentLSTM + SentimentGRU + SimpleRNN 통합)."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden_dim: int,
        output_dim: int,
        cell_type: str = "lstm",
        n_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        rnn_dropout = dropout if n_layers > 1 else 0.0
        rnn_cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell_type]
        self.rnn = rnn_cls(embedding_dim, hidden_dim, num_layers=n_layers, batch_first=True, dropout=rnn_dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.dropout(self.embedding(x))
        out = self.rnn(embedded)
        hidden = out[1][0] if isinstance(self.rnn, nn.LSTM) else out[1]
        return self.fc(hidden[-1])


def demo_bidirectional_shapes() -> None:
    print("=== 1. Bidirectional Multi-layer RNN & LSTM (with proj_size) ===")
    batch_size, seq_len, input_size, hidden_size, num_layers = 4, 6, 128, 256, 3
    x = torch.randn(batch_size, seq_len, input_size)

    rnn = nn.RNN(input_size, hidden_size, num_layers=num_layers, batch_first=True, bidirectional=True)
    h0 = torch.zeros(num_layers * 2, batch_size, hidden_size)
    out, hn = rnn(x, h0)
    print(f"  Bi-RNN  outputs={tuple(out.shape)}, hidden={tuple(hn.shape)}")

    proj_size = 64
    lstm = nn.LSTM(
        input_size, hidden_size, num_layers=num_layers, batch_first=True, bidirectional=True, proj_size=proj_size
    )
    h0_l = torch.zeros(num_layers * 2, batch_size, proj_size)
    c0_l = torch.zeros(num_layers * 2, batch_size, hidden_size)
    out_l, (hn_l, cn_l) = lstm(x, (h0_l, c0_l))
    print(f"  Bi-LSTM outputs={tuple(out_l.shape)}, h_n={tuple(hn_l.shape)}, c_n={tuple(cn_l.shape)}")


def demo_lstm_vs_gru_toy() -> None:
    print("\n=== 2. Toy Sentiment Classification: RNN vs LSTM vs GRU ===")
    torch.manual_seed(42)
    seqs = [
        torch.tensor([1, 5, 23, 67, 89, 34]),
        torch.tensor([45, 78, 12, 34]),
        torch.tensor([1, 5, 23, 67]),
        torch.tensor([45, 78, 12, 34, 90]),
    ]
    x_pad = pad_sequence(seqs, batch_first=True, padding_value=0)
    y = torch.tensor([1, 0, 1, 0], dtype=torch.long)
    print(f"  Padded batch shape: {tuple(x_pad.shape)}")

    criterion = nn.CrossEntropyLoss()
    for cell in ("rnn", "lstm", "gru"):
        model = SentimentSeqModel(vocab_size=200, embedding_dim=32, hidden_dim=32, output_dim=2, cell_type=cell)
        opt = optim.Adam(model.parameters(), lr=0.01)
        for _ in range(15):
            model.train()
            loss = criterion(model(x_pad), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            acc = (model(x_pad).argmax(dim=1) == y).float().mean().item() * 100
        print(f"  {cell.upper():4s} | final loss={loss.item():.4f} | toy acc={acc:.1f}%")


def save_concept_plots(show: bool) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # RNN vs LSTM 문장 길이별 개념 곡선 (09_text_processing/04)
    lengths = [5, 10, 20, 50, 100, 200]
    axes[0].plot(lengths, [95, 90, 75, 50, 25, 10], "r-o", label="RNN (concept)")
    axes[0].plot(lengths, [95, 94, 92, 88, 82, 75], "b-s", label="LSTM (concept)")
    axes[0].set_title("Sequence Length: RNN vs LSTM (Conceptual)")
    axes[0].set_xlabel("Sentence Length (tokens)")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # 학습/검증 곡선 모니터링 예시 (09_text_processing/08, 15, 17 통합)
    epochs = [1, 2, 3, 4, 5]
    axes[1].plot(epochs, [1.2, 0.9, 0.7, 0.6, 0.5], "o-", label="Train Loss (demo)")
    axes[1].plot(epochs, [1.3, 1.0, 0.8, 0.7, 0.7], "s--", label="Val Loss (demo)")
    axes[1].set_title("Training & Validation Monitoring Example")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    out_path = OUTPUT_DIR / "07_rnn_lstm_concepts.png"
    plt.savefig(out_path, dpi=120)
    print(f"\nSaved concept plot to: {out_path}")
    if show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    demo_bidirectional_shapes()
    demo_lstm_vs_gru_toy()
    save_concept_plots(show=not args.no_show)


if __name__ == "__main__":
    main()

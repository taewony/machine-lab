"""
08_transformer / 02_positional_encoding.py
원본 참고 / Original: 07_transformer/예제 7.01 위치 인코딩.ipynb

실행 / Run (외부 패키지 불필요 / Zero extra deps):
  uv run --no-sync python torch_lab/pytorch_step_by_step/08_transformer/02_positional_encoding.py --no-show
"""

import argparse
import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import torch
from torch import nn

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))

        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[: x.size(0)]
        return self.dropout(x)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    enc = PositionalEncoding(d_model=128, max_len=50)
    pe = enc.pe.squeeze(1).numpy()
    print(f"Positional encoding buffer shape: {tuple(enc.pe.shape)}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4.5))
    plt.pcolormesh(pe, cmap="RdBu")
    plt.xlabel("Embedding Dimension")
    plt.ylabel("Position")
    plt.title("Sinusoidal Positional Encoding")
    plt.colorbar()
    plt.tight_layout()
    out_path = OUTPUT_DIR / "08_positional_encoding.png"
    plt.savefig(out_path, dpi=120)
    print(f"Saved plot to: {out_path}")
    if not args.no_show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close()


if __name__ == "__main__":
    main()

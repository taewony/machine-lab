"""
08_transformer / 01_self_attention_fundamentals.py
원본 참고 / Original: 07_transformer/01~04, 06, 07, 12(연습1·연습2)
병합 / Merged:
- 개념 직관 → 수동 벡터 가중합 → Scaled Dot-Product Self-Attention →
  nn.MultiheadAttention → 인코더-디코더 다이어그램 & 히트맵 저장까지 통합.

실행 / Run (외부 패키지 불필요 / Zero extra deps):
  uv run --no-sync python torch_lab/pytorch_step_by_step/08_transformer/01_self_attention_fundamentals.py --no-show
"""

import argparse
import math
from pathlib import Path

import matplotlib
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import torch
from torch import nn
import torch.nn.functional as F

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def scaled_dot_product_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    weights = F.softmax(scores, dim=-1)
    return torch.matmul(weights, v), weights


def demo_intuition() -> None:
    print("=== 1. Intuition: Weighted Sum of Word Vectors ===")
    words = ["The", "cat", "sat", "on", "the", "mat"]
    vectors = {
        "The": [0.1, 0.2, 0.3],
        "cat": [0.5, 0.8, 0.2],
        "sat": [0.7, 0.1, 0.9],
        "on": [0.2, 0.6, 0.4],
        "the": [0.1, 0.2, 0.3],
        "mat": [0.8, 0.3, 0.5],
    }
    scores = {"The": 0.1, "cat": 1.0, "sat": 0.8, "on": 0.3, "the": 0.1, "mat": 0.6}
    new_cat = [sum(scores[w] * vectors[w][d] for w in words) for d in range(3)]
    print(f"  Original 'cat' vector : {vectors['cat']}")
    print(f"  Updated  'cat' vector : {[round(x, 3) for x in new_cat]}")


def demo_qkv_and_multihead() -> tuple[list[str], torch.Tensor]:
    print("\n=== 2. Scaled Dot-Product Self-Attention (Q, K, V) ===")
    torch.manual_seed(42)
    sentence = "AI learns to understand language"
    words = sentence.split()
    d_model = 16
    emb = torch.randn(len(words), d_model)
    w_q = torch.randn(d_model, d_model) * 0.2
    w_k = torch.randn(d_model, d_model) * 0.2
    w_v = torch.randn(d_model, d_model) * 0.2

    out, weights = scaled_dot_product_attention(emb @ w_q, emb @ w_k, emb @ w_v)
    print(f"  output shape  : {tuple(out.shape)}")
    print(f"  weights shape : {tuple(weights.shape)} | row sums: {weights.sum(dim=-1).tolist()}")

    print("\n=== 3. PyTorch nn.MultiheadAttention ===")
    mha = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)
    x = torch.randn(2, 10, 512)
    attn_out, attn_w = mha(x, x, x)
    print(f"  input={tuple(x.shape)} -> out={tuple(attn_out.shape)}, weights={tuple(attn_w.shape)}")
    return words, weights.detach()


def save_plots(words: list[str], weights: torch.Tensor, show: bool) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    im = axes[0].imshow(weights.numpy(), cmap="Blues")
    axes[0].set_xticks(range(len(words)))
    axes[0].set_xticklabels(words, rotation=35)
    axes[0].set_yticks(range(len(words)))
    axes[0].set_yticklabels(words)
    axes[0].set_title("Self-Attention Weights Heatmap")
    fig.colorbar(im, ax=axes[0])
    for i in range(len(words)):
        for j in range(len(words)):
            val = weights[i, j].item()
            axes[0].text(j, i, f"{val:.2f}", ha="center", va="center", color="red" if val > 0.3 else "black", fontsize=8)

    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.add_patch(Rectangle((0.6, 2.0), 3.0, 2.4, edgecolor="tab:blue", facecolor="none", lw=2))
    ax.text(2.1, 4.6, "Encoder", ha="center", fontsize=11, weight="bold")
    ax.add_patch(Rectangle((1.1, 2.7), 2.0, 0.8, edgecolor="tab:blue", facecolor="lightblue", lw=1.5))
    ax.text(2.1, 3.1, "Self-Attention", ha="center", fontsize=9)

    ax.add_patch(Rectangle((6.4, 2.0), 3.0, 2.4, edgecolor="tab:green", facecolor="none", lw=2))
    ax.text(7.9, 4.6, "Decoder", ha="center", fontsize=11, weight="bold")
    ax.add_patch(Rectangle((6.9, 2.7), 2.0, 0.8, edgecolor="tab:green", facecolor="lightgreen", lw=1.5))
    ax.text(7.9, 3.1, "Masked / Cross-Attn", ha="center", fontsize=8.5)

    ax.annotate("", xy=(6.4, 3.1), xytext=(3.6, 3.1), arrowprops=dict(arrowstyle="->", lw=2, color="tab:red"))
    ax.text(5.0, 3.35, "Cross-Attn (K, V)", ha="center", color="tab:red", fontsize=9)
    ax.set_title("Simplified Transformer Architecture")
    ax.axis("off")

    plt.tight_layout()
    out_path = OUTPUT_DIR / "08_self_attention.png"
    plt.savefig(out_path, dpi=120)
    print(f"\nSaved plot to: {out_path}")
    if show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    demo_intuition()
    words, weights = demo_qkv_and_multihead()
    save_plots(words, weights, show=not args.no_show)


if __name__ == "__main__":
    main()

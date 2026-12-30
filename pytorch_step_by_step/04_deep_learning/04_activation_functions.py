"""
04_deep_learning / 04_activation_functions.py
원본 참고 / Original: 04_deep_learning/08_*, 09_* (Sigmoid, Tanh, ReLU)

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/04_deep_learning/04_activation_functions.py --no-show
"""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-show", action="store_true", help="Do not open GUI window")
    args = parser.parse_args()

    x = torch.linspace(-10, 10, 400)
    y_sig = torch.sigmoid(x).numpy()
    y_tanh = torch.tanh(x).numpy()
    y_relu = torch.relu(x).numpy()
    x_np = x.numpy()

    for name, arr in [("Sigmoid", y_sig), ("Tanh", y_tanh), ("ReLU", y_relu)]:
        print(f"{name:8s} | min={arr.min():7.3f} | max={arr.max():7.3f} | at x=0: {arr[len(arr)//2]:.3f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))

    for ax, y, title, color in [
        (axes[0], y_sig, "Sigmoid", "tab:blue"),
        (axes[1], y_tanh, "Tanh", "tab:orange"),
        (axes[2], y_relu, "ReLU", "tab:green"),
    ]:
        ax.plot(x_np, y, color=color, linewidth=2)
        ax.set_title(title)
        ax.set_xlabel("Input")
        ax.set_ylabel("Output")
        ax.grid(True, alpha=0.3)

    axes[3].plot(x_np, y_sig, label="Sigmoid", color="tab:blue")
    axes[3].plot(x_np, y_tanh, label="Tanh", color="tab:orange")
    axes[3].plot(x_np, y_relu, label="ReLU", color="tab:green")
    axes[3].set_ylim(-1.5, 4.0)
    axes[3].set_title("Comparison")
    axes[3].set_xlabel("Input")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend()

    plt.tight_layout()
    out_path = OUTPUT_DIR / "04_activation_functions.png"
    plt.savefig(out_path, dpi=120)
    print(f"Saved plot to: {out_path}")

    if not args.no_show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close()


if __name__ == "__main__":
    main()

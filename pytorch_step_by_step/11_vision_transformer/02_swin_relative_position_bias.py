"""
11_vision_transformer / 02_swin_relative_position_bias.py
원본 참고 / Original: 10_Vision_Transformer/예제 10.10~10.12 스윈 트랜스포머 모델 구조.ipynb

실행 / Run (외부 패키지 불필요 / Zero extra deps):
  uv run --no-sync python torch_lab/pytorch_step_by_step/11_vision_transformer/02_swin_relative_position_bias.py
"""

import torch


def main() -> None:
    window_size = 2
    coords_h = torch.arange(window_size)
    coords_w = torch.arange(window_size)
    coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing="ij"))
    coords_flatten = torch.flatten(coords, 1)  # (2, W*W)

    relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
    print("relative_coords shape:", tuple(relative_coords.shape))

    x_coords = relative_coords[0].clone() + (window_size - 1)
    y_coords = relative_coords[1].clone() + (window_size - 1)
    x_coords *= 2 * window_size - 1

    relative_position_index = x_coords + y_coords
    print("\nX shifted & scaled:\n", x_coords)
    print("\nY shifted:\n", y_coords)
    print("\nRelative position index matrix:\n", relative_position_index)

    num_heads = 1
    bias_table = torch.zeros((2 * window_size - 1) ** 2, num_heads)
    bias = bias_table[relative_position_index.view(-1)].view(window_size * window_size, window_size * window_size, -1)
    print("\nrelative_position_bias shape:", tuple(bias.shape))


if __name__ == "__main__":
    main()

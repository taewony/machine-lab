"""
02_tensor_basics / 01_tensor_creation_and_dims.py
원본 참고 / Original: 02_tensor_basics/01_1_리스트나_배열로부터_직접_생성.py,
                     02_텐서_차원별_완전_정복.py
수정 사항 / Fix: 원본 02_텐서_차원별_완전_정복.py의 `import torch` 누락 수정.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/02_tensor_basics/01_tensor_creation_and_dims.py
"""

import torch


def creation_methods() -> None:
    print("=== 1. Direct Creation & Special Functions ===")
    tensor1d = torch.tensor([1, 2, 3])
    tensor2d = torch.tensor([[1, 2, 3], [4, 5, 6]])
    print(f"1D tensor:\n{tensor1d}")
    print(f"2D tensor:\n{tensor2d}")

    zeros_t = torch.zeros((2, 3))
    ones_t = torch.ones((2, 3))
    full_t = torch.full((2, 2), 7)
    arange_t = torch.arange(0, 10, step=2)
    linspace_t = torch.linspace(0, 1, steps=5)

    print(f"\nzeros(2, 3):\n{zeros_t}")
    print(f"ones(2, 3):\n{ones_t}")
    print(f"full((2, 2), 7):\n{full_t}")
    print(f"arange(0, 10, 2): {arange_t}")
    print(f"linspace(0, 1, 5): {linspace_t}")

    print("\n=== 2. Random Tensors ===")
    torch.manual_seed(42)
    print(f"rand(2, 3)  [0, 1):\n{torch.rand((2, 3))}")
    print(f"randn(2, 3) N(0,1):\n{torch.randn((2, 3))}")


def explore_dimensions() -> None:
    print("\n=== 3. Real-world Meaning of Tensor Dimensions ===")
    loss_value = torch.tensor(0.245)
    print(f"0D Scalar (loss)         : shape={loss_value.shape}, dim={loss_value.dim()}, value={loss_value.item()}")

    word_emb = torch.tensor([0.2, -0.1, 0.8, 0.5])
    print(f"1D Vector (embedding)    : shape={word_emb.shape}, dim={word_emb.dim()}")

    gray_img = torch.randint(0, 256, (4, 4))
    print(f"2D Matrix (gray image)   : shape={gray_img.shape}, dim={gray_img.dim()}")

    color_img = torch.randint(0, 256, (3, 4, 4))  # (C, H, W)
    print(f"3D Tensor (RGB image)    : shape={color_img.shape}, dim={color_img.dim()}  -> (C, H, W)")

    batch_imgs = torch.randint(0, 256, (2, 3, 4, 4))  # (N, C, H, W)
    print(f"4D Tensor (image batch)  : shape={batch_imgs.shape}, dim={batch_imgs.dim()}  -> (N, C, H, W)")


def main() -> None:
    creation_methods()
    explore_dimensions()


if __name__ == "__main__":
    main()

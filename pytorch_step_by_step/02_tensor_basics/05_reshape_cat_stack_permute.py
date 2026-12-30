"""
02_tensor_basics / 05_reshape_cat_stack_permute.py
원본 참고 / Original: 02_tensor_basics/10_1_텐서_합치기_torch_cat_torch_stack.py,
                     23_도전01.py
수정 사항 / Fix: 원본 10_1 파일의 `import torch` 누락 수정.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/02_tensor_basics/05_reshape_cat_stack_permute.py
"""

import torch


def main() -> None:
    print("=== 1. Concatenating & Stacking ===")
    t1 = torch.tensor([1, 2, 3])
    t2 = torch.tensor([4, 5, 6])

    cat_res = torch.cat((t1, t2), dim=0)
    stack_row = torch.stack((t1, t2), dim=0)
    stack_col = torch.stack((t1, t2), dim=1)

    print(f"cat(dim=0)   shape={tuple(cat_res.shape)}: {cat_res}")
    print(f"stack(dim=0) shape={tuple(stack_row.shape)}:\n{stack_row}")
    print(f"stack(dim=1) shape={tuple(stack_col.shape)}:\n{stack_col}")

    print("\n=== 2. Splitting & Chunking ===")
    big = torch.arange(10)
    print(f"split(size=3) : {torch.split(big, 3)}")
    print(f"chunk(n=3)    : {torch.chunk(big, 3)}")

    print("\n=== 3. Transpose, Permute, Squeeze, Unsqueeze ===")
    matrix = torch.tensor([[1, 2, 3], [4, 5, 6]])
    print(f"matrix.T shape={tuple(matrix.T.shape)}:\n{matrix.T}")

    tensor_3d = torch.randn(2, 3, 4)
    permuted = tensor_3d.permute(2, 1, 0)
    print(f"permute (2,3,4) -> {tuple(permuted.shape)}")

    x = torch.tensor([[[1, 2, 3]]])  # (1, 1, 3)
    squeezed = x.squeeze()           # (3,)
    unsqueezed = squeezed.unsqueeze(0)  # (1, 3)
    print(f"squeeze: {tuple(x.shape)} -> {tuple(squeezed.shape)} -> unsqueeze(0): {tuple(unsqueezed.shape)}")

    print("\n=== 4. Challenge 01: Reshape -> Transpose -> Flatten ===")
    original = torch.tensor([1, 2, 3, 4, 5, 6])
    step1 = original.reshape(2, 3)
    step2 = step1.T
    step3 = step2.flatten()
    print(f"original : {original}")
    print(f"step1 (reshape 2x3):\n{step1}")
    print(f"step2 (transpose 3x2):\n{step2}")
    print(f"step3 (flatten): {step3}")
    print(f"equal to original? {torch.equal(original, step3)}  (transpose reorders memory!)")


if __name__ == "__main__":
    main()

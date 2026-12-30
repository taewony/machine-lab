"""
02_tensor_basics / 04_indexing_slicing_masking.py
원본 참고 / Original: 02_tensor_basics/06_1_인덱싱_슬라이싱.py,
                     07_마스크텐서.py, 08_마스크_텐서_활용.py, 09_복잡한_조건.py,
                     22_연습1_-_텐서_생성_및_기초_연산.py
수정 사항 / Fix: 원본 08/09 파일의 data, mask 미정의 NameError를 단일 독립 스크립트로 해결.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/02_tensor_basics/04_indexing_slicing_masking.py
"""

import torch


def main() -> None:
    print("=== 1. Indexing & Slicing ===")
    data = torch.tensor([[10, 20, 30], [40, 50, 60], [70, 80, 90]])
    print(f"data:\n{data}")
    print(f"data[0, 1]     = {data[0, 1]}")
    print(f"data[1:, :]    =\n{data[1:, :]}")
    print(f"data[:, -1]    = {data[:, -1]}")

    print("\n=== 2. Boolean Masking ===")
    mask = data > 50
    print(f"mask (data > 50):\n{mask}")
    print(f"data[mask]     = {data[mask]}")

    # 복합 조건: &, |, ~ 사용 (괄호 필수!)
    mask_complex = (data > 30) & (data < 80)
    print(f"\ncomplex mask (30 < data < 80):\n{mask_complex}")
    print(f"data[mask_complex] = {data[mask_complex]}")

    # 원본 보존을 위해 clone() 후 수정
    modified = data.clone()
    modified[mask] = -1
    print(f"\nmodified (values > 50 set to -1):\n{modified}")

    print("\n=== 3. Practice: 4x4 grid & random negative filter ===")
    grid = torch.arange(1, 17).view(4, 4)
    print(f"grid[1, 2] (row 2, col 3) = {grid[1, 2]}")
    print(f"last two rows:\n{grid[2:, :]}")

    torch.manual_seed(0)
    rnd = torch.randn(3, 4)
    print(f"\nnegative values in random (3, 4): {rnd[rnd < 0]}")


if __name__ == "__main__":
    main()

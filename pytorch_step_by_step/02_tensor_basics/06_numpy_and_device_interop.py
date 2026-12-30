"""
02_tensor_basics / 06_numpy_and_device_interop.py
원본 참고 / Original: 02_tensor_basics/11~18번 파일
수정 사항 / Fix: 12/13/15번 파일의 NameError 및 `import torch` 누락 해결, CPU/GPU 안전 실행.

핵심 개념 / Key Concept:
- CPU에서 torch.from_numpy()와 .numpy()는 메모리를 공유한다(복사 없음).
- GPU 텐서를 NumPy로 변환하려면 반드시 .detach().cpu().numpy() 순서를 거쳐야 한다.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/02_tensor_basics/06_numpy_and_device_interop.py
"""

import numpy as np
import torch


def main() -> None:
    print("=== 1. NumPy <-> PyTorch (Shared Memory on CPU) ===")
    np_arr = np.array([1, 2, 3])
    t_shared = torch.from_numpy(np_arr)
    t_copy = torch.tensor(np_arr)  # 항상 복사본 생성

    print(f"Before edit | np_arr={np_arr}, from_numpy={t_shared}, tensor()={t_copy}")
    np_arr[0] = 100
    print(f"After  edit | np_arr={np_arr}, from_numpy={t_shared}, tensor()={t_copy}")
    print("-> Notice: torch.from_numpy() shares memory, torch.tensor() copies data!")

    # PyTorch -> NumPy
    back_to_np = t_shared.numpy()
    print(f"\nTensor -> NumPy: {back_to_np} (type={type(back_to_np).__name__})")

    print("\n=== 2. Device Selection & Moving Tensors ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Selected device: {device}")

    x = torch.tensor([1.0, 2.0, 3.0]).to(device)
    print(f"x device: {x.device}")

    x_cpu = x.cpu()
    print(f"x_cpu device: {x_cpu.device}")

    # Autograd가 붙은 GPU 텐서도 안전하게 변환
    x_grad = torch.tensor([1.0, 2.0, 3.0], device=device, requires_grad=True)
    np_safe = x_grad.detach().cpu().numpy()
    print(f"Safe GPU+grad -> NumPy: {np_safe} (type={type(np_safe).__name__})")


if __name__ == "__main__":
    main()

"""
03_pytorch_basics / 01_tensor_props_and_devices.py
원본 참고 / Original: 03_pytorch_basics/ex_3.01 ~ ex_3.08
수정 사항 / Fix:
- 구버전 deprecated API(`torch.cuda.FloatTensor`)와 무조건적인 `.to("cuda")`/`.to("mps")` 호출 제거.
- CUDA / MPS / CPU 환경 어디서나 오류 없이 실행되도록 이식성 개선.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/03_pytorch_basics/01_tensor_props_and_devices.py
"""

import numpy as np
import torch


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    print("=== ex_3.01: Tensor Creation ===")
    print("tensor([1, 2, 3])     :", torch.tensor([1, 2, 3]))
    print("tensor 2x3 float      :\n", torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    print("int64 tensor          :", torch.tensor([1, 2, 3], dtype=torch.int64))
    print("float32 tensor        :", torch.tensor([1, 2, 3], dtype=torch.float32))

    print("\n=== ex_3.02 ~ 3.04: Properties, Reshape & Dtype ===")
    t = torch.rand((1, 2), dtype=torch.float32)
    print(f"t = {t}, shape={t.shape}, dtype={t.dtype}, device={t.device}")
    t_reshaped = t.reshape(2, 1)
    print(f"reshaped shape={t_reshaped.shape}:\n{t_reshaped}")

    print("\n=== ex_3.05 ~ 3.06: Portable Device Placement ===")
    device = get_device()
    cpu_t = torch.tensor([1.0, 2.0, 3.0])
    dev_t = cpu_t.to(device)
    back_cpu = dev_t.cpu()
    print(f"selected device : {device}")
    print(f"cpu_t.device    : {cpu_t.device}")
    print(f"dev_t.device    : {dev_t.device}")
    print(f"back_cpu.device : {back_cpu.device}")

    print("\n=== ex_3.07 ~ 3.08: NumPy <-> Tensor ===")
    ndarray = np.array([1, 2, 3], dtype=np.uint8)
    print("torch.tensor(ndarray)    :", torch.tensor(ndarray), torch.tensor(ndarray).dtype)
    print("torch.from_numpy(ndarray):", torch.from_numpy(ndarray), torch.from_numpy(ndarray).dtype)

    out_np = dev_t.detach().cpu().numpy()
    print(f"tensor -> numpy          : {out_np} (type={type(out_np).__name__})")


if __name__ == "__main__":
    main()

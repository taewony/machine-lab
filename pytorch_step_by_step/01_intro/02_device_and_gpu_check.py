"""
01_intro / 02_device_and_gpu_check.py
원본 참고 / Original: 01_pytorch_intro/06_import_torch.py, 11_연습_4.py
수정 사항 / Fix: 원본 06_import_torch.py의 f-string 누락 버그('{torch.__version__}') 수정.

학습 목표 / Learning Objectives:
- 설치된 PyTorch 버전과 CUDA/MPS/CPU 가용성을 확인한다.
- 이식 가능한 device 선택 패턴을 익힌다.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/01_intro/02_device_and_gpu_check.py
"""

import torch


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    print("=" * 55)
    print("PyTorch Environment & Device Check")
    print("=" * 55)

    # 수정됨: 원본의 f-string 누락 수정
    print(f"PyTorch Version : {torch.__version__}")
    print(f"CUDA Available  : {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        props = torch.cuda.get_device_properties(0)
        print(f"GPU Count       : {count}")
        print(f"GPU 0 Name      : {torch.cuda.get_device_name(0)}")
        print(f"GPU 0 VRAM      : {props.total_memory / 1024**3:.2f} GB")
        print(f"Compute Cap     : {props.major}.{props.minor}")
        print(f"CUDA Build Ver  : {torch.version.cuda}")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        print("Apple Silicon MPS backend is available.")
    else:
        print("No GPU detected. Running on CPU mode.")

    device = get_device()
    x = torch.tensor([1.0, 2.0, 3.0], device=device)
    y = x * 2
    print(f"\nSelected device : {device}")
    print(f"Test tensor op  : {y} (device={y.device})")


if __name__ == "__main__":
    main()

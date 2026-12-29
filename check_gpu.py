import platform
import torch

def check_gpu_specs():
    print("=" * 55)
    print(f"OS Environment   : {platform.system()} {platform.release()}")
    print(f"Python Version   : {platform.python_version()}")
    print(f"PyTorch Version  : {torch.__version__}")
    print("=" * 55)

    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available   : {cuda_available}")

    if cuda_available:
        device_count = torch.cuda.device_count()
        print(f"CUDA Build Ver.  : {torch.version.cuda}")
        print(f"cuDNN Version    : {torch.backends.cudnn.version()}")
        print(f"Detected GPUs    : {device_count}")
        print("-" * 55)

        for i in range(device_count):
            props = torch.cuda.get_device_properties(i)
            total_vram_gb = props.total_memory / (1024**3)
            print(f"[GPU {i}] {props.name}")
            print(f"  - Total VRAM      : {total_vram_gb:.2f} GB")
            print(f"  - Compute Cap.    : {props.major}.{props.minor}")
            print(f"  - Multiprocessors : {props.multi_processor_count}")

        # Actual tensor operation test
        try:
            x = torch.tensor([1.0, 2.0, 3.0], device="cuda:0")
            print("-" * 55)
            print(f"GPU tensor op * test: {x * 2}")
            x = torch.randn(1000, 1000, device="cuda")
            print(f"GPU tensor op @ test: {(x @ x).sum().item()}")  # runs a real GPU kernel
        except Exception as e:
            print(f"GPU tensor op test failed: {e}")
    else:
        print("\n[Notice] PyTorch currently cannot detect any GPU.")
        if "+cpu" in torch.__version__:
            print("-> CPU-only PyTorch is installed. Please add the CUDA index to pyproject.toml.")
        else:
            print("-> Please check your NVIDIA GPU driver installation and CUDA compatibility.")

    print("=" * 55)


if __name__ == "__main__":
    check_gpu_specs()
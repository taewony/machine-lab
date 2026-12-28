import platform
import torch


def check_gpu_specs():
    print("=" * 55)
    print(f"OS 환경          : {platform.system()} {platform.release()}")
    print(f"Python 버전      : {platform.python_version()}")
    print(f"PyTorch 버전     : {torch.__version__}")
    print("=" * 55)

    cuda_available = torch.cuda.is_available()
    print(f"CUDA 사용 가능   : {cuda_available}")

    if cuda_available:
        device_count = torch.cuda.device_count()
        print(f"빌드 CUDA 버전   : {torch.version.cuda}")
        print(f"cuDNN 버전       : {torch.backends.cudnn.version()}")
        print(f"감지된 GPU 개수  : {device_count}개")
        print("-" * 55)

        for i in range(device_count):
            props = torch.cuda.get_device_properties(i)
            total_vram_gb = props.total_memory / (1024**3)
            print(f"[GPU {i}] {props.name}")
            print(f"  - 총 VRAM 용량 : {total_vram_gb:.2f} GB")
            print(f"  - Compute Cap  : {props.major}.{props.minor}")
            print(f"  - 멀티프로세서 : {props.multi_processor_count}개")

        # 실제 텐서 연산 테스트
        try:
            x = torch.tensor([1.0, 2.0, 3.0], device="cuda:0")
            print("-" * 55)
            print(f"GPU tensor op * test: {x * 2}")
            x = torch.randn(1000, 1000, device='cuda')
            print(f"GPU tensor op @ test: {(x @ x).sum().item()}")  # runs a real GPU kernel
        except Exception as e:
            print(f"GPU 텐서 연산 테스트 실패: {e}")
    else:
        print("\n[안내] 현재 PyTorch가 GPU를 인식하지 못합니다.")
        if "+cpu" in torch.__version__:
            print("-> CPU 전용 PyTorch가 설치되어 있습니다. pyproject.toml에 CUDA 인덱스를 추가하세요.")
        else:
            print("-> NVIDIA GPU 드라이버 설치 여부 및 CUDA 호환성을 확인하세요.")

    print("=" * 55)


if __name__ == "__main__":
    check_gpu_specs()

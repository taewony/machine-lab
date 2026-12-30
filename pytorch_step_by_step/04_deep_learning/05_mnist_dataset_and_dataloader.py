"""
04_deep_learning / 05_mnist_dataset_and_dataloader.py
원본 참고 / Original: 04_deep_learning/10_mnist_데이터셋_전처리.py, 11_dataloader_사용.py
수정 사항 / Fix: 11번 파일의 train_dataset 미정의 NameError 해결 + 공용 data/mnist 경로 사용.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/04_deep_learning/05_mnist_dataset_and_dataloader.py
"""

from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

MNIST_DIR = Path(__file__).resolve().parent.parent / "data" / "mnist"


def main() -> None:
    transform = transforms.Compose(
        [
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )

    train_dataset = datasets.MNIST(root=MNIST_DIR, train=True, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

    images, labels = next(iter(train_loader))
    print(f"MNIST data dir    : {MNIST_DIR}")
    print(f"Total train items : {len(train_dataset):,}")
    print(f"Batch image shape : {tuple(images.shape)}  (N, C, H, W)")
    print(f"Batch label shape : {tuple(labels.shape)}")
    print(f"First 10 labels   : {labels[:10].tolist()}")
    print(f"Normalized range  : [{images.min().item():.3f}, {images.max().item():.3f}]")


if __name__ == "__main__":
    main()

"""
09_image_classification / 01_alexnet_inference.py
원본 참고 / Original: 08_Image_classification/예제 8.01~8.04 알렉스넷 모델 실습.ipynb
개선 사항 / Improvement:
- 누락된 `../datasets/imagenet_classes.txt` 없이도 `weights.meta["categories"]`에서 클래스 이름 자동 로드.
- `torchinfo`를 선택적 import 처리.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/09_image_classification/01_alexnet_inference.py --images img1.jpg img2.jpg
"""

import argparse
from pathlib import Path

from PIL import Image
import torch
from torch.nn import functional as F
from torchvision import models, transforms


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, nargs="+", required=True, help="Image paths for Top-5 inference")
    args = parser.parse_args()

    weights = models.AlexNet_Weights.IMAGENET1K_V1
    classes = weights.meta["categories"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = models.alexnet(weights=weights).eval().to(device)
    try:
        from torchinfo import summary  # type: ignore

        summary(model, (1, 3, 224, 224), device=str(device))
    except ImportError:
        print(f"AlexNet loaded ({sum(p.numel() for p in model.parameters()):,} params)")

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    tensors = [transform(Image.open(p).convert("RGB")) for p in args.images]
    batch = torch.stack(tensors).to(device)
    print(f"Input batch shape: {tuple(batch.shape)}")

    with torch.no_grad():
        probs = F.softmax(model(batch), dim=-1)
        top_probs, top_idxs = probs.topk(5)

    for path, p_row, i_row in zip(args.images, top_probs.cpu().tolist(), top_idxs.cpu().tolist()):
        print(f"\n[{path.name}] Top-5 predictions:")
        for prob, idx in zip(p_row, i_row):
            print(f"  - {classes[idx]:<30s} : {prob * 100:5.2f}%")


if __name__ == "__main__":
    main()

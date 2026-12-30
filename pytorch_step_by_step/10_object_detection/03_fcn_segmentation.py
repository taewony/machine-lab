"""
10_object_detection / 03_fcn_segmentation.py
원본 참고 / Original: 09_Object_Detection/예제 9.13~9.19 FCN 모델 실습.ipynb
수정 사항 / Fix:
- 원본의 키워드 오타 `fcn_resnet50(weight=...)` -> `weights=...` 수정.
- 클래스가 테스트셋에 없을 때 mIoU 0 나눗셈(ZeroDivisionError) 방지.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/10_object_detection/03_fcn_segmentation.py --data-root path/to/datasets --no-show
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import segmentation

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"


class VOCSegmentationDataset(Dataset):
    def __init__(self, root: Path, train: bool = True, transform=None, target_transform=None):
        self.voc_dir = root / "VOCdevkit" / "VOC2012"
        split = "train" if train else "val"
        with (self.voc_dir / "classes.json").open("r", encoding="utf-8") as f:
            self.categories = json.load(f)
        self.files = (self.voc_dir / "ImageSets" / "Segmentation" / f"{split}.txt").read_text(encoding="utf-8").splitlines()
        self.transform = transform
        self.target_transform = target_transform

    def __getitem__(self, idx: int):
        name = self.files[idx]
        image = Image.open(self.voc_dir / "JPEGImages" / f"{name}.jpg").convert("RGB")
        mask = np.array(Image.open(self.voc_dir / "SegmentationClass" / f"{name}.png"))
        mask = np.where(mask == 255, 0, mask)
        target = torch.tensor(mask, dtype=torch.long).unsqueeze(0)
        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            target = self.target_transform(target)
        return image, target

    def __len__(self) -> int:
        return len(self.files)


def update_iou(targets: np.ndarray, preds: np.ndarray, ious: np.ndarray, counts: dict[int, int], num_classes: int = 21) -> None:
    for cls in range(num_classes):
        inter = float(np.sum((preds == targets) & (targets == cls)))
        union = float(np.sum(targets == cls) + np.sum(preds == cls) - inter)
        if union > 0:
            ious[cls] += inter / union
            counts[cls] += 1


def save_mask_preview(images: torch.Tensor, masks: torch.Tensor, preds: torch.Tensor, categories: dict, out_path: Path, show: bool) -> None:
    def colorize(target: torch.Tensor, shape: tuple[int, int, int]) -> np.ndarray:
        m = target.squeeze().cpu().numpy().astype(np.uint8)
        cm = np.zeros(shape, dtype=np.uint8)
        for i in range(1, 21):
            cm[m == i] = categories[str(i)]["color"]
        return cm

    n = min(4, images.size(0))
    fig, axes = plt.subplots(n, 3, figsize=(10, 3 * n))
    if n == 1:
        axes = np.expand_dims(axes, 0)
    for row in range(n):
        im = images[row].cpu().numpy().transpose(1, 2, 0)
        axes[row, 0].imshow(im)
        axes[row, 0].set_title("Image")
        axes[row, 1].imshow(colorize(masks[row], im.shape))
        axes[row, 1].set_title("Ground Truth")
        axes[row, 2].imshow(colorize(preds[row], im.shape))
        axes[row, 2].set_title("Prediction")
        for c in range(3):
            axes[row, c].axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    print(f"Saved segmentation preview -> {out_path}")
    if show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=BASE_DIR / "data")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    img_tf = transforms.Compose([transforms.PILToTensor(), transforms.ConvertImageDtype(torch.float32), transforms.Resize((224, 224))])
    mask_tf = transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.NEAREST)

    train_ds = VOCSegmentationDataset(args.data_root, train=True, transform=img_tf, target_transform=mask_tf)
    test_ds = VOCSegmentationDataset(args.data_root, train=False, transform=img_tf, target_transform=mask_tf)
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, drop_last=True)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False)

    num_classes = 21
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 수정됨: 원본의 weight= 오타 -> weights=
    model = segmentation.fcn_resnet50(
        weights=segmentation.FCN_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1,
        num_classes=num_classes,
    ).to(device)
    optimizer = optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.001, momentum=0.9, weight_decay=0.0005)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for imgs, tgts in train_loader:
            imgs, tgts = imgs.to(device), tgts.to(device).squeeze(1)
            loss = criterion(model(imgs)["out"], tgts)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"Epoch {epoch:2d}/{args.epochs} | Loss: {total / max(len(train_loader), 1):.4f}")

    model.eval()
    ious = np.zeros(num_classes)
    counts: dict[int, int] = defaultdict(int)
    with torch.no_grad():
        for imgs, tgts in test_loader:
            preds = model(imgs.to(device))["out"].argmax(dim=1).cpu().numpy()
            update_iou(tgts.squeeze(1).numpy(), preds, ious, counts, num_classes)
        sample_imgs, sample_masks = next(iter(test_loader))
        sample_preds = model(sample_imgs.to(device))["out"].argmax(dim=1).cpu()

    valid = [ious[c] / counts[c] for c in range(1, num_classes) if counts[c] > 0]
    print(f"mIoU (foreground classes present={len(valid)}/20): {float(np.mean(valid)) if valid else 0.0:.4f}")
    save_mask_preview(sample_imgs, sample_masks, sample_preds, train_ds.categories, OUTPUT_DIR / "10_fcn_voc.png", not args.no_show)


if __name__ == "__main__":
    main()

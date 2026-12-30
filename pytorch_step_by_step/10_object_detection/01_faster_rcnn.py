"""
10_object_detection / 01_faster_rcnn.py
원본 참고 / Original: 09_Object_Detection/예제 9.01~9.09 Faster R-CNN 모델 실습.ipynb

필요 패키지 / Required packages:
  uv pip install pycocotools

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/10_object_detection/01_faster_rcnn.py --data-root path/to/coco --no-show
"""

import argparse
from pathlib import Path

import torch
from torch import optim
from torch.utils.data import DataLoader
from torchvision import models, ops, transforms
from torchvision.models.detection import FasterRCNN, rpn

from coco_utils import COCODataset, detection_collator, evaluate_coco, train_detection_epoch, visualize_sample

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"


def build_model(num_classes: int) -> FasterRCNN:
    backbone = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
    backbone.out_channels = 512
    anchor_generator = rpn.AnchorGenerator(sizes=((32, 64, 128, 256, 512),), aspect_ratios=((0.5, 1.0, 2.0),))
    roi_pooler = ops.MultiScaleRoIAlign(featmap_names=["0"], output_size=(7, 7), sampling_ratio=2)
    return FasterRCNN(backbone=backbone, num_classes=num_classes, rpn_anchor_generator=anchor_generator, box_roi_pool=roi_pooler)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=BASE_DIR / "data" / "coco")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--num-classes", type=int, default=3)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    tf = transforms.Compose([transforms.PILToTensor(), transforms.ConvertImageDtype(torch.float32)])
    train_ds = COCODataset(args.data_root, train=True, transform=tf)
    test_ds = COCODataset(args.data_root, train=False, transform=tf)
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, drop_last=True, collate_fn=detection_collator)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, collate_fn=detection_collator)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.num_classes).to(device)
    optimizer = optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.001, momentum=0.9, weight_decay=0.0005)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    for epoch in range(1, args.epochs + 1):
        loss = train_detection_epoch(model, train_loader, optimizer, device)
        scheduler.step()
        print(f"Epoch {epoch:2d}/{args.epochs} | Loss: {loss:.4f}")

    visualize_sample(model, test_loader, test_ds.categories, device, OUTPUT_DIR / "10_faster_rcnn.png", show=not args.no_show)
    evaluate_coco(model, test_loader, device, iou_type="bbox")


if __name__ == "__main__":
    main()

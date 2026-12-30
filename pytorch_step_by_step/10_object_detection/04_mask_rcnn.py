"""
10_object_detection / 04_mask_rcnn.py
원본 참고 / Original: 09_Object_Detection/예제 9.20~9.24 Mask R-CNN 모델 실습.ipynb
수정 사항 / Fix:
- coco_utils.py 공유로 COCODataset/draw_bbox/학습/평가 중복 제거.
- 원본의 `except Exception: pass` 후 미정의 mask 참조 버그 및 deprecated `plt.cm.get_cmap` 수정.

필요 패키지 / Required packages:
  uv pip install pycocotools

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/10_object_detection/04_mask_rcnn.py --data-root path/to/coco --no-show
"""

import argparse
from pathlib import Path

import torch
from torch import optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

from coco_utils import COCODataset, detection_collator, evaluate_coco, train_detection_epoch, visualize_sample

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"


def build_model(num_classes: int, hidden_layer: int = 256):
    model = maskrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    in_channels = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_channels, hidden_layer, num_classes)
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=BASE_DIR / "data" / "coco")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--num-classes", type=int, default=3)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    tf = transforms.Compose([transforms.PILToTensor(), transforms.ConvertImageDtype(torch.float32)])
    train_ds = COCODataset(args.data_root, train=True, transform=tf, include_masks=True)
    test_ds = COCODataset(args.data_root, train=False, transform=tf, include_masks=True)
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, drop_last=True, collate_fn=detection_collator)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, collate_fn=detection_collator)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.num_classes).to(device)
    optimizer = optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.005, momentum=0.9, weight_decay=0.0005)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    for epoch in range(1, args.epochs + 1):
        loss = train_detection_epoch(model, train_loader, optimizer, device)
        scheduler.step()
        print(f"Epoch {epoch:2d}/{args.epochs} | Loss: {loss:.4f}")

    visualize_sample(
        model, test_loader, test_ds.categories, device, OUTPUT_DIR / "10_mask_rcnn.png", show_masks=True, show=not args.no_show
    )
    evaluate_coco(model, test_loader, device, iou_type="segm")


if __name__ == "__main__":
    main()

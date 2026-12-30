"""
10_object_detection / 02_ssd_resnet34.py
원본 참고 / Original: 09_Object_Detection/예제 9.10~9.12 SSD 모델 실습.ipynb

필요 패키지 / Required packages:
  uv pip install pycocotools

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/10_object_detection/02_ssd_resnet34.py --data-root path/to/coco --no-show
"""

import argparse
from collections import OrderedDict
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import ResNet34_Weights, resnet34
from torchvision.models.detection import ssd
from torchvision.models.detection.anchor_utils import DefaultBoxGenerator

from coco_utils import COCODataset, detection_collator, evaluate_coco, train_detection_epoch, visualize_sample

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"


class SSDBackbone(nn.Module):
    def __init__(self, backbone: nn.Module):
        super().__init__()
        layer0 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.features = nn.Sequential(layer0, backbone.layer1, backbone.layer2, backbone.layer3)
        self.upsampling = nn.Sequential(nn.Conv2d(256, 512, kernel_size=1), nn.ReLU(inplace=True))
        self.extra = nn.ModuleList(
            [
                nn.Sequential(backbone.layer4, nn.Conv2d(512, 1024, kernel_size=1), nn.ReLU(inplace=True)),
                nn.Sequential(nn.Conv2d(1024, 256, 1), nn.ReLU(True), nn.Conv2d(256, 512, 3, stride=2, padding=1), nn.ReLU(True)),
                nn.Sequential(nn.Conv2d(512, 128, 1), nn.ReLU(True), nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.ReLU(True)),
                nn.Sequential(nn.Conv2d(256, 128, 1), nn.ReLU(True), nn.Conv2d(128, 256, 3), nn.ReLU(True)),
                nn.Sequential(nn.Conv2d(256, 128, 1), nn.ReLU(True), nn.Conv2d(128, 256, 3), nn.ReLU(True)),
                nn.Sequential(nn.Conv2d(256, 128, 1), nn.ReLU(True), nn.Conv2d(128, 256, 4), nn.ReLU(True)),
            ]
        )

    def forward(self, x: torch.Tensor) -> OrderedDict[str, torch.Tensor]:
        x = self.features(x)
        outputs = [self.upsampling(x)]
        for block in self.extra:
            x = block(x)
            outputs.append(x)
        return OrderedDict([(str(i), v) for i, v in enumerate(outputs)])


def retrieve_out_channels(model: nn.Module, size: tuple[int, int]) -> list[int]:
    model.eval()
    with torch.no_grad():
        device = next(model.parameters()).device
        feats = model(torch.zeros((1, 3, size[1], size[0]), device=device))
        if isinstance(feats, torch.Tensor):
            feats = OrderedDict([("0", feats)])
        channels = [t.size(1) for t in feats.values()]
    model.train()
    return channels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=BASE_DIR / "data" / "coco")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--num-classes", type=int, default=3)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = SSDBackbone(resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)).to(device)
    print("SSD backbone output channels:", retrieve_out_channels(backbone, (512, 512)))

    anchor_gen = DefaultBoxGenerator(
        aspect_ratios=[[2], [2, 3], [2, 3], [2, 3], [2, 3], [2], [2]],
        scales=[0.07, 0.15, 0.33, 0.51, 0.69, 0.87, 1.05, 1.20],
        steps=[8, 16, 32, 64, 100, 300, 512],
    )
    model = ssd.SSD(backbone=backbone, anchor_generator=anchor_gen, size=(512, 512), num_classes=args.num_classes).to(device)

    tf = transforms.Compose([transforms.PILToTensor(), transforms.ConvertImageDtype(torch.float32)])
    train_ds = COCODataset(args.data_root, train=True, transform=tf)
    test_ds = COCODataset(args.data_root, train=False, transform=tf)
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, drop_last=True, collate_fn=detection_collator)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, collate_fn=detection_collator)

    optimizer = optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.001, momentum=0.9, weight_decay=0.0005)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    for epoch in range(1, args.epochs + 1):
        loss = train_detection_epoch(model, train_loader, optimizer, device)
        scheduler.step()
        print(f"Epoch {epoch:2d}/{args.epochs} | Loss: {loss:.4f}")

    visualize_sample(model, test_loader, test_ds.categories, device, OUTPUT_DIR / "10_ssd_resnet34.png", show=not args.no_show)
    evaluate_coco(model, test_loader, device, iou_type="bbox")


if __name__ == "__main__":
    main()

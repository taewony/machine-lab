"""
10_object_detection / coco_utils.py
공통 COCO 데이터셋, 시각화, 학습, 평가 유틸리티
(원본 Faster R-CNN / SSD / Mask R-CNN 3회 중복 코드 통합).
"""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import to_pil_image


def detection_collator(batch):
    return tuple(zip(*batch))


class COCODataset(Dataset):
    """바운딩 박스 및 선택적 폴리곤 마스크를 지원하는 통합 COCO Dataset."""

    def __init__(self, root: Path | str, train: bool = True, transform=None, include_masks: bool = False):
        from pycocotools.coco import COCO  # type: ignore

        self.root = Path(root)
        split = "train" if train else "val"
        ann_file = self.root / "annotations" / f"{split}_annotations.json"
        self.coco = COCO(str(ann_file))
        self.image_dir = self.root / split
        self.transform = transform
        self.include_masks = include_masks
        self.categories = {0: "background", **{cat["id"]: cat["name"] for cat in self.coco.cats.values()}}
        self.img_ids = list(self.coco.imgs.keys())

    def _polygon_to_mask(self, segmentations, width: int, height: int) -> np.ndarray:
        from pycocotools import mask as mask_utils  # type: ignore

        if not segmentations:
            return np.zeros((height, width), dtype=np.uint8)
        rles = mask_utils.frPyObjects(segmentations, height, width)
        decoded = mask_utils.decode(rles)
        if decoded.ndim == 3:
            return np.clip(decoded.sum(axis=2), 0, 1).astype(np.uint8)
        return (decoded > 0).astype(np.uint8)

    def __getitem__(self, index: int):
        img_id = self.img_ids[index]
        file_name = self.coco.loadImgs(img_id)[0]["file_name"]
        image = Image.open(self.image_dir / file_name).convert("RGB")
        width, height = image.size

        boxes, labels, masks = [], [], []
        for ann in self.coco.loadAnns(self.coco.getAnnIds(img_id)):
            x, y, w, h = ann["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(ann["category_id"])
            if self.include_masks:
                masks.append(self._polygon_to_mask(ann.get("segmentation", []), width, height))

        target = {
            "image_id": torch.tensor([img_id], dtype=torch.int64),
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }
        if self.include_masks:
            mask_arr = np.stack(masks, axis=0) if masks else np.zeros((0, height, width), dtype=np.uint8)
            target["masks"] = torch.tensor(mask_arr, dtype=torch.uint8)

        if self.transform is not None:
            image = self.transform(image)
        return image, target

    def __len__(self) -> int:
        return len(self.img_ids)


def draw_bbox(ax, box, text: str, color: str, mask: np.ndarray | None = None) -> None:
    ax.add_patch(
        plt.Rectangle(
            xy=(box[0], box[1]),
            width=box[2] - box[0],
            height=box[3] - box[1],
            fill=False,
            edgecolor=color,
            linewidth=2,
        )
    )
    ax.annotate(text=text, xy=(box[0], max(box[1] - 4, 0)), color=color, weight="bold", fontsize=11)
    if mask is not None:
        masked = np.ma.masked_where(mask == 0, mask)
        cmap_name = {"blue": "Blues", "red": "Reds"}.get(color, "Greens")
        # 수정됨: deprecated plt.cm.get_cmap -> matplotlib.colormaps
        cmap = matplotlib.colormaps[cmap_name]
        ax.imshow(cmap(plt.Normalize(0, 1)(masked)), interpolation="nearest", alpha=0.3)


def train_detection_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        optimizer.zero_grad()
        losses.backward()
        optimizer.step()
        total_loss += float(losses.item())
    return total_loss / max(len(loader), 1)


def evaluate_coco(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    iou_type: str = "bbox",
) -> None:
    from pycocotools import mask as mask_utils  # type: ignore
    from pycocotools.cocoeval import COCOeval  # type: ignore

    model.eval()
    detections = []
    with torch.no_grad():
        for images, targets in loader:
            outputs = model([img.to(device) for img in images])
            for tgt, out in zip(targets, outputs):
                image_id = int(tgt["image_id"].item())
                boxes = out["boxes"].cpu().numpy()
                boxes[:, 2] -= boxes[:, 0]
                boxes[:, 3] -= boxes[:, 1]
                scores = out["scores"].cpu().numpy()
                labels = out["labels"].cpu().numpy()
                masks = out["masks"].squeeze(1).cpu().numpy() if iou_type == "segm" and "masks" in out else None

                for idx in range(len(boxes)):
                    det = {
                        "image_id": image_id,
                        "category_id": int(labels[idx]),
                        "bbox": [round(float(c), 2) for c in boxes[idx]],
                        "score": float(scores[idx]),
                    }
                    if masks is not None:
                        binary = np.asfortranarray((masks[idx] > 0.5).astype(np.uint8))
                        det["segmentation"] = mask_utils.encode(binary)
                    detections.append(det)

    if not detections:
        print("No detections produced for COCO evaluation.")
        return
    coco_gt = loader.dataset.coco
    coco_dt = coco_gt.loadRes(detections)
    evaluator = COCOeval(coco_gt, coco_dt, iouType=iou_type)
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()


def visualize_sample(
    model: torch.nn.Module,
    loader: DataLoader,
    categories: dict[int, str],
    device: torch.device,
    out_path: Path,
    threshold: float = 0.5,
    show_masks: bool = False,
    show: bool = False,
) -> None:
    model.eval()
    images, targets = next(iter(loader))
    with torch.no_grad():
        out = model([images[0].to(device)])[0]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(to_pil_image(images[0]))

    boxes = out["boxes"].cpu().numpy()
    labels = out["labels"].cpu().numpy()
    scores = out["scores"].cpu().numpy()
    keep = scores >= threshold
    masks = (out["masks"].squeeze(1).cpu().numpy() >= threshold).astype(np.uint8) if show_masks and "masks" in out else None

    for idx in np.where(keep)[0]:
        draw_bbox(ax, boxes[idx], f"{categories.get(int(labels[idx]), labels[idx])} {scores[idx]:.2f}", "red", masks[idx] if masks is not None else None)
    for idx, (box, label) in enumerate(zip(targets[0]["boxes"].numpy(), targets[0]["labels"].numpy())):
        tmask = targets[0]["masks"][idx].numpy() if show_masks and "masks" in targets[0] else None
        draw_bbox(ax, box, categories.get(int(label), str(label)), "blue", tmask)

    ax.axis("off")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    print(f"Saved detection preview -> {out_path}")
    if show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)

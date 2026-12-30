# Stage 10: Object Detection & Segmentation (`10_object_detection`)

> **한국어 문서:** [README.md](README.md)  
> Original folder: [`torch_lab/09_Object_Detection/`](../../09_Object_Detection/) (5 notebooks → 1 shared helper + 5 `.py` scripts)

Consolidates duplicated COCO dataset, visualization, training, and evaluation logic across Faster R-CNN, SSD, and Mask R-CNN into `coco_utils.py`, while fixing bugs in FCN, Mask R-CNN, and YOLOv8-Pose.

## Files

| File | Key Concepts | Original Ref | Extra Packages |
|---|---|---|---|
| `coco_utils.py` | Shared COCO Dataset, drawing, train/eval (`bbox`/`segm`) | Ex 9.01–9.24 | `pycocotools` |
| `01_faster_rcnn.py` | VGG-16 Faster R-CNN | Ex 9.01–9.09 | `pycocotools` |
| `02_ssd_resnet34.py` | Custom `SSDBackbone` + SSD | Ex 9.10–9.12 | `pycocotools` |
| `03_fcn_segmentation.py` | VOC2012 FCN-ResNet50 + mIoU | Ex 9.13–9.19 | None |
| `04_mask_rcnn.py` | Mask R-CNN instance segmentation | Ex 9.20–9.24 | `pycocotools` |
| `05_yolov8_pose.py` | YOLOv8 detection + pose (`--mode raw\|boxes\|pose`) | Ex 9.25–9.30 | `ultralytics`, `opencv-python` |

## Key Fixes & Merges
- Deduplicated `COCODataset`, `draw_bbox`, training loop, and `COCOeval` into `coco_utils.py`.
- Fixed FCN keyword typo (`weight=` → `weights=`) and `mIoU` division-by-zero.
- Fixed Mask R-CNN unsafe `except: pass` polygon parsing and deprecated `plt.cm.get_cmap`.
- Fixed YOLOv8 `ultralytics.utils.plotting` import, ignored `iou`/`conf` args, and merged 3 duplicate `VideoCapture` loops.

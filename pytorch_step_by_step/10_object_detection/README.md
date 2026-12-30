# 10단계: 객체 탐지 & 분할 (`10_object_detection`)

> **English version:** [README.en.md](README.en.md)  
> 원본 폴더: [`torch_lab/09_Object_Detection/`](../../09_Object_Detection/) (노트북 5개 → 공통 유틸 1개 + 독립 `.py` 5개)

Faster R-CNN, SSD(ResNet-34), FCN(VOC2012), Mask R-CNN, YOLOv8-Pose의 반복 코드를 `coco_utils.py`로 통합하고 모든 구버전/오타 버그를 수정했습니다.

## 파일 구성

| 파일명 | 핵심 개념 | 원본 매핑 | 추가 패키지 |
|---|---|---|---|
| `coco_utils.py` | 공통 COCO Dataset, 시각화, 학습/평가(`bbox`/`segm`) | 9.01~9.24 공통화 | `pycocotools` |
| `01_faster_rcnn.py` | VGG-16 기반 Faster R-CNN | 예제 9.01~9.09 | `pycocotools` |
| `02_ssd_resnet34.py` | 커스텀 `SSDBackbone` + SSD | 예제 9.10~9.12 | `pycocotools` |
| `03_fcn_segmentation.py` | VOC2012 FCN-ResNet50 분할 + mIoU | 예제 9.13~9.19 | 없음 |
| `04_mask_rcnn.py` | Mask R-CNN 인스턴스 분할 | 예제 9.20~9.24 | `pycocotools` |
| `05_yolov8_pose.py` | YOLOv8 객체 탐지 + 포즈 (`--mode raw\|boxes\|pose`) | 예제 9.25~9.30 | `ultralytics`, `opencv-python` |

## 원본 대비 주요 버그 수정·병합
- **대규모 중복 제거**: 3개 모델에 복사되어 있던 `COCODataset`, `draw_bbox`, 학습 루프, `COCOeval` 코드를 `coco_utils.py`로 단일화.
- **FCN 오타/0 나눗셈 수정**: `fcn_resnet50(weight=...)` → `weights=...`, 존재하지 않는 클래스에 대한 `mIoU` ZeroDivisionError 방지.
- **Mask R-CNN 버그 수정**: `except: pass` 후 미정의 `mask` 참조 버그 제거, deprecated `plt.cm.get_cmap` → `matplotlib.colormaps`.
- **YOLOv8 최신 경로/버그 수정**: `ultralytics.utils.plotting` 경로 수정, `iou`/`conf` 인자 무시 버그 수정, 3개의 중복 `VideoCapture` 루프 병합.

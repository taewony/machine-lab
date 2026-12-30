# 9단계: 이미지 분류 & 시각화 (`09_image_classification`)

> **English version:** [README.en.md](README.en.md)  
> 원본 폴더: [`torch_lab/08_Image_classification/`](../../08_Image_classification/) (노트북 6개 → 독립 `.py` 4개)

AlexNet 추론, VGG-16 전이학습, **ResNet(18~152) 직접 구현**, **CAM / Grad-CAM** 시각화까지 간결하게 정리했습니다.

## 파일 구성

| 파일명 | 핵심 개념 | 원본 매핑 | 추가 패키지 |
|---|---|---|---|
| `01_alexnet_inference.py` | AlexNet Top-5 추론 (`weights.meta` 활용) | 예제 8.01~8.04 | `torchinfo` (선택) |
| `02_vgg16_transfer_learning.py` | `ImageFolder` 시각화 + VGG-16 미세조정 | 예제 8.05~8.09 병합 | 없음 |
| `03_resnet_from_scratch.py` | `BasicBlock`, `BottleneckBlock`, ResNet-18~152 구현 | 예제 8.10~8.13 | 없음 |
| `04_cam_and_gradcam.py` | CAM & Grad-CAM (`--method cam\|gradcam\|both`) | 예제 8.14~8.20 병합 | 없음 |

## 원본 대비 주요 개선 사항
- **`imagenet_classes.txt` 의존 제거**: `AlexNet_Weights.IMAGENET1K_V1.meta["categories"]`에서 클래스 이름 자동 로드.
- **hook 누수 방지**: `GradCAM.remove_hooks()`를 `finally` 블록에서 호출해 forward/backward hook 정리.
- **학습/평가 모드 명시**: `02_vgg16_transfer_learning.py`에 `model.train()` / `model.eval()` 명확히 분리.

# Stage 9: Image Classification & Interpretability (`09_image_classification`)

> **한국어 문서:** [README.md](README.md)  
> Original folder: [`torch_lab/08_Image_classification/`](../../08_Image_classification/) (6 notebooks → 4 `.py` scripts)

Covers AlexNet Top-5 inference, VGG-16 transfer learning, **ResNet-18/34/50/101/152 from scratch**, and **CAM / Grad-CAM** visualization.

## Files

| File | Key Concepts | Original Ref | Extra Packages |
|---|---|---|---|
| `01_alexnet_inference.py` | AlexNet Top-5 inference using `weights.meta` | Ex 8.01–8.04 | `torchinfo` (optional) |
| `02_vgg16_transfer_learning.py` | `ImageFolder` preview + VGG-16 fine-tuning | Ex 8.05–8.09 merged | None |
| `03_resnet_from_scratch.py` | `BasicBlock`, `BottleneckBlock`, ResNet-18–152 | Ex 8.10–8.13 | None |
| `04_cam_and_gradcam.py` | CAM & Grad-CAM (`--method cam\|gradcam\|both`) | Ex 8.14–8.20 merged | None |

## Key Improvements
- Replaced missing `imagenet_classes.txt` with `weights.meta["categories"]`.
- Added `GradCAM.remove_hooks()` inside a `finally` block to prevent hook leaks.
- Separated `model.train()` and `model.eval()` explicitly in VGG-16 fine-tuning.

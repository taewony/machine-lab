"""
09_image_classification / 04_cam_and_gradcam.py
원본 참고 / Original: 08_Image_classification/예제 8.14~8.17 클래스 활성화 맵 실습.ipynb,
                     예제 8.18~8.20 Grad-CAM 실습.ipynb
병합 및 개선 / Merged & Fixed:
- CAM과 Grad-CAM을 단일 스크립트(`--method cam|gradcam|both`)로 통합.
- Grad-CAM에서 forward/backward hook 핸들을 저장해 `remove_hooks()`로 메모리 누수 방지.
- `output.argmax(axis=1)` -> `output.argmax(dim=1)`로 정리하고 결과를 outputs/에 저장.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/09_image_classification/04_cam_and_gradcam.py --image path/to/img.jpg --no-show
"""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models, transforms

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


class GradCAM:
    def __init__(self, model: nn.Module, layer_name: str = "layer4", sub_name: str = "conv2"):
        self.model = model.eval()
        self.feature_map: torch.Tensor | None = None
        self.gradient: torch.Tensor | None = None
        self._handles = []
        target = dict(self.model.named_children())[layer_name][-1]
        sub_module = dict(target.named_children())[sub_name]
        self._handles.append(sub_module.register_forward_hook(self._forward_hook))
        self._handles.append(sub_module.register_full_backward_hook(self._backward_hook))

    def _forward_hook(self, module, inp, out):
        self.feature_map = out

    def _backward_hook(self, module, grad_in, grad_out):
        self.gradient = grad_out[0]

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        class_idxs = out.argmax(dim=1)
        one_hot = torch.zeros_like(out)
        one_hot[torch.arange(out.size(0), device=out.device), class_idxs] = 1.0

        self.model.zero_grad()
        out.backward(gradient=one_hot)

        assert self.feature_map is not None and self.gradient is not None
        alpha = self.gradient.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((alpha * self.feature_map).sum(dim=1))
        return cam.detach()


def compute_cam(model: nn.Module, tensor: torch.Tensor) -> np.ndarray:
    features = nn.Sequential(*list(model.children())[:-2])
    with torch.no_grad():
        logits = model(tensor)
        class_idx = int(logits.argmax(dim=1).item())
        weights = model.fc.weight[class_idx].reshape(-1, 1, 1)
        fmap = features(tensor).squeeze(0)
        cam = (fmap * weights).sum(dim=0)
    return cam.cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--method", choices=["cam", "gradcam", "both"], default="both")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    image = Image.open(args.image).convert("RGB")
    tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    tensor = tf(image).unsqueeze(0)
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).eval()

    results: list[tuple[str, np.ndarray]] = []
    if args.method in ("cam", "both"):
        raw_cam = compute_cam(model, tensor)
        cam_up = F.interpolate(
            torch.tensor(raw_cam).unsqueeze(0).unsqueeze(0), size=(image.height, image.width), mode="bilinear"
        ).squeeze().numpy()
        results.append(("CAM", cam_up))

    if args.method in ("gradcam", "both"):
        gcam = GradCAM(model, layer_name="layer4", sub_name="conv2")
        try:
            g = gcam(tensor)[0]
        finally:
            gcam.remove_hooks()
        g_up = F.interpolate(g.unsqueeze(0).unsqueeze(0), size=(image.height, image.width), mode="bilinear").squeeze().cpu().numpy()
        results.append(("Grad-CAM", g_up))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(results), figsize=(5.5 * len(results), 5))
    if len(results) == 1:
        axes = [axes]
    for ax, (title, heat) in zip(axes, results):
        ax.imshow(image)
        ax.imshow(heat, cmap="jet", alpha=0.5)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    out_path = OUTPUT_DIR / "09_cam_gradcam.png"
    plt.savefig(out_path, dpi=120)
    print(f"Saved visualization to: {out_path}")
    if not args.no_show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()

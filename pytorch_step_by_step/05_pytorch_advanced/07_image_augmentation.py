"""
05_pytorch_advanced / 07_image_augmentation.py
원본 참고 / Original: 04_pytorch_advanced/예제 4.16~4.24 이미지 데이터 증강 실습.ipynb
수정 사항 / Fix:
- 없는 `../datasets/images/cat.jpg`, `dog.jpg` 대신 깔끔한 합성 샘플 이미지를 자동 생성.
- 미설치된 `imgaug` 대신 순수 NumPy로 Salt & Pepper 노이즈와 비(Rain) 효과 구현.
- 원본 cell 2 버그 수정: ToTensor()의 (C, H, W)를 plt.imshow()용 (H, W, C)로 변환.

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/05_pytorch_advanced/07_image_augmentation.py --no-show
"""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
import torch
from torchvision import transforms

BASE_DIR = Path(__file__).resolve().parent.parent
IMG_DIR = BASE_DIR / "data" / "images"
OUTPUT_DIR = BASE_DIR / "outputs"


def make_synthetic_sample(path: Path, palette: tuple[tuple[int, int, int], tuple[int, int, int]], label: str) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 512, 512
    c1, c2 = palette
    y_grid = np.linspace(0, 1, h)[:, None]
    x_grid = np.linspace(0, 1, w)[None, :]
    img_arr = np.zeros((h, w, 3), dtype=np.uint8)
    for ch in range(3):
        img_arr[:, :, ch] = np.clip((c1[ch] * (1 - x_grid) + c2[ch] * x_grid) * (0.6 + 0.4 * y_grid), 0, 255)
    img = Image.fromarray(img_arr)
    draw = ImageDraw.Draw(img)
    # 간단한 도형(귀/얼굴/눈)으로 회전·뒤집기·크롭 효과가 명확히 보이게 구성
    draw.ellipse((120, 140, 392, 412), fill=(250, 240, 225), outline=(40, 40, 40), width=6)
    draw.polygon([(140, 190), (165, 80), (225, 160)], fill=(250, 240, 225), outline=(40, 40, 40))
    draw.polygon([(372, 190), (347, 80), (287, 160)], fill=(250, 240, 225), outline=(40, 40, 40))
    draw.ellipse((195, 235, 225, 265), fill=(35, 35, 35))
    draw.ellipse((287, 235, 317, 265), fill=(35, 35, 35))
    draw.polygon([(242, 290), (270, 290), (256, 312)], fill=(220, 110, 120))
    draw.text((20, 20), label, fill=(255, 255, 255))
    img.save(path)
    return path


class SaltPepperAndRain:
    """imgaug 대체용 순수 NumPy 노이즈 + 빗줄기 증강."""

    def __init__(self, sp_prob: float = 0.04, rain_drops: int = 120, seed: int = 42):
        self.sp_prob = sp_prob
        self.rain_drops = rain_drops
        self.rng = np.random.default_rng(seed)

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.array(img).copy()
        h, w, _ = arr.shape
        mask = self.rng.random((h, w))
        arr[mask < self.sp_prob / 2] = 0
        arr[mask > 1.0 - self.sp_prob / 2] = 255
        out = Image.fromarray(arr)
        draw = ImageDraw.Draw(out)
        for _ in range(self.rain_drops):
            rx = int(self.rng.integers(0, w))
            ry = int(self.rng.integers(0, h))
            length = int(self.rng.integers(15, 35))
            draw.line((rx, ry, rx + 4, ry + length), fill=(220, 235, 255), width=2)
        return out


class Mixup:
    def __init__(self, target: Image.Image, size: tuple[int, int] = (256, 256), alpha: float = 0.5):
        self.target = np.array(target.resize(size), dtype=np.float32)
        self.size = size
        self.alpha = alpha

    def __call__(self, image: Image.Image) -> Image.Image:
        src = np.array(image.resize(self.size), dtype=np.float32)
        mixed = src * self.alpha + self.target * (1.0 - self.alpha)
        return Image.fromarray(np.clip(mixed, 0, 255).astype(np.uint8))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(42)
    cat_path = make_synthetic_sample(IMG_DIR / "cat_sample.png", ((70, 130, 210), (220, 140, 80)), "SAMPLE A (CAT)")
    dog_path = make_synthetic_sample(IMG_DIR / "dog_sample.png", ((60, 170, 110), (190, 80, 170)), "SAMPLE B (DOG)")

    cat_img = Image.open(cat_path).convert("RGB")
    dog_img = Image.open(dog_path).convert("RGB")

    # (C, H, W) -> (H, W, C) 변환 시연 (원본 cell 2 버그 수정)
    t_img = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])(cat_img)
    print(f"ToTensor shape: {tuple(t_img.shape)}  -> permute(1,2,0) for matplotlib: {tuple(t_img.permute(1, 2, 0).shape)}")

    augs = [
        ("Original", cat_img.resize((256, 256))),
        ("Rotate + Flip", transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomRotation(degrees=30),
            transforms.RandomHorizontalFlip(p=1.0),
        ])(cat_img)),
        ("Crop + Pad", transforms.Compose([
            transforms.RandomCrop((360, 360)),
            transforms.Pad(padding=30, fill=(127, 127, 255)),
            transforms.Resize((256, 256)),
        ])(cat_img)),
        ("Random Affine", transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomAffine(degrees=15, translate=(0.15, 0.15), scale=(0.85, 1.15), shear=15),
        ])(cat_img)),
        ("ColorJitter", transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.15),
        ])(cat_img)),
        ("Salt&Pepper + Rain", transforms.Compose([
            transforms.Resize((256, 256)),
            SaltPepperAndRain(sp_prob=0.04, rain_drops=100),
        ])(cat_img)),
        ("RandomErasing", transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.RandomErasing(p=1.0, value=0),
            transforms.RandomErasing(p=1.0, value="random"),
            transforms.ToPILImage(),
        ])(cat_img)),
        ("Target (Mixup B)", dog_img.resize((256, 256))),
        ("Mixup (0.5A + 0.5B)", Mixup(dog_img, size=(256, 256), alpha=0.5)(cat_img)),
    ]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 3, figsize=(9.5, 9.5))
    for ax, (title, im) in zip(axes.ravel(), augs):
        ax.imshow(im)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    plt.suptitle("PyTorch Image Augmentation Gallery", fontsize=13, weight="bold")
    plt.tight_layout()
    out_path = OUTPUT_DIR / "05_image_augmentation.png"
    plt.savefig(out_path, dpi=120)
    print(f"Saved augmentation gallery to: {out_path}")

    if not args.no_show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()

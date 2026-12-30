"""
11_vision_transformer / vit_common.py
공통 FashionMNIST 서브셋, Transform, Trainer, 혼동 행렬 유틸리티
(원본 ViT / Swin / CvT 3회 중복 코드 통합).
"""

from collections import defaultdict
from itertools import chain
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from torch.utils.data import Subset
from torchvision import datasets, transforms

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "fashion_mnist"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"


def subset_sampler(dataset, num_classes: int, max_len: int) -> Subset:
    """수정됨: deprecated `dataset.train_labels` -> `dataset.targets` 사용."""
    target_idx: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(dataset.targets):
        target_idx[int(label)].append(idx)
    indices = list(chain.from_iterable(target_idx[c][:max_len] for c in range(num_classes)))
    return Subset(dataset, indices)


def load_fashion_mnist_subsets(train_per_class: int = 1000, test_per_class: int = 100):
    train_ds = datasets.FashionMNIST(root=DATA_DIR, download=True, train=True)
    test_ds = datasets.FashionMNIST(root=DATA_DIR, download=True, train=False)
    classes = train_ds.classes
    class_to_idx = train_ds.class_to_idx
    return (
        subset_sampler(train_ds, len(classes), train_per_class),
        subset_sampler(test_ds, len(classes), test_per_class),
        classes,
        class_to_idx,
    )


def build_image_transform(image_processor) -> transforms.Compose:
    size_cfg = image_processor.size
    if "height" in size_cfg and "width" in size_cfg:
        hw = (size_cfg["height"], size_cfg["width"])
    else:
        edge = size_cfg["shortest_edge"]
        hw = (edge, edge)
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Resize(size=hw),
            transforms.Lambda(lambda x: x.repeat(3, 1, 1)),  # Grayscale -> 3ch RGB
            transforms.Normalize(mean=image_processor.image_mean, std=image_processor.image_std),
        ]
    )


def make_collator(transform):
    def _collate(data):
        images, labels = zip(*data)
        pixel_values = torch.stack([transform(img) for img in images])
        return {"pixel_values": pixel_values, "labels": torch.tensor(labels, dtype=torch.long)}

    return _collate


def compute_macro_f1(eval_pred) -> dict[str, float]:
    """외부 evaluate 패키지 없이도 동작하는 순수 NumPy Macro-F1 계산."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    f1s = []
    for cls in np.unique(labels):
        tp = float(np.sum((preds == cls) & (labels == cls)))
        fp = float(np.sum((preds == cls) & (labels != cls)))
        fn = float(np.sum((preds != cls) & (labels == cls)))
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return {"f1": float(np.mean(f1s))}


def build_trainer(
    model_init_fn,
    output_name: str,
    train_ds,
    eval_ds,
    image_processor,
    epochs: int = 3,
    batch_size: int = 16,
):
    from transformers import Trainer, TrainingArguments  # type: ignore

    transform = build_image_transform(image_processor)
    args = TrainingArguments(
        output_dir=str(MODEL_DIR / output_name),
        save_strategy="epoch",
        eval_strategy="epoch",  # 최신 transformers (구버전은 evaluation_strategy)
        learning_rate=1e-5,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.001,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=125,
        remove_unused_columns=False,
        seed=7,
    )
    return Trainer(
        model_init=model_init_fn,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=make_collator(transform),
        compute_metrics=compute_macro_f1,
        processing_class=image_processor,  # 최신 transformers (구버전은 tokenizer=)
    )


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str], out_path: Path, show: bool) -> None:
    num_classes = len(classes)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, cbar=False, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(out_path.stem)
    plt.xticks(rotation=40, ha="right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    print(f"Saved confusion matrix -> {out_path}")
    if show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)

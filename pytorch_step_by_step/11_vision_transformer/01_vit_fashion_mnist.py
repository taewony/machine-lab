"""
11_vision_transformer / 01_vit_fashion_mnist.py
원본 참고 / Original: 10_Vision_Transformer/예제 10.01~10.09 ViT 모델 실습 (1)(2).ipynb
수정 사항 / Fix:
- vit_common.py로 중복 데이터/콜레이터/Trainer 코드 통합.
- 10.08~10.09의 `ignore_mismatched_sizes=True` 누락 버그 수정.

필요 패키지 / Required packages:
  uv pip install transformers

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/11_vision_transformer/01_vit_fashion_mnist.py --inspect-only
  uv run --no-sync python torch_lab/pytorch_step_by_step/11_vision_transformer/01_vit_fashion_mnist.py --epochs 3 --no-show
"""

import argparse

from torch.utils.data import DataLoader

from vit_common import (
    OUTPUT_DIR,
    build_image_transform,
    build_trainer,
    load_fashion_mnist_subsets,
    make_collator,
    save_confusion_matrix,
)

MODEL_ID = "google/vit-base-patch16-224-in21k"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    from transformers import AutoImageProcessor, ViTForImageClassification  # type: ignore

    train_sub, test_sub, classes, class_to_idx = load_fashion_mnist_subsets()
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    transform = build_image_transform(processor)

    def model_init(_=None):
        return ViTForImageClassification.from_pretrained(
            MODEL_ID,
            num_labels=len(classes),
            id2label={idx: lbl for lbl, idx in class_to_idx.items()},
            label2id=class_to_idx,
            ignore_mismatched_sizes=True,
        )

    loader = DataLoader(train_sub, batch_size=4, shuffle=True, collate_fn=make_collator(transform))
    batch = next(iter(loader))
    model = model_init()
    print("image shape             :", tuple(batch["pixel_values"].shape))
    print("patch embeddings shape  :", tuple(model.vit.embeddings.patch_embeddings(batch["pixel_values"]).shape))
    print("[CLS] + patch emb shape :", tuple(model.vit.embeddings(batch["pixel_values"]).shape))
    if args.inspect_only:
        return

    trainer = build_trainer(model_init, "ViT-FashionMNIST", train_sub, test_sub, processor, args.epochs, args.batch_size)
    trainer.train()
    outputs = trainer.predict(test_sub)
    save_confusion_matrix(
        outputs.label_ids,
        outputs.predictions.argmax(axis=1),
        classes,
        OUTPUT_DIR / "11_vit_confusion_matrix.png",
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()

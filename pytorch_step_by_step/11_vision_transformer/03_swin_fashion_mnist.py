"""
11_vision_transformer / 03_swin_fashion_mnist.py
원본 참고 / Original: 10_Vision_Transformer/예제 10.13~10.19 스윈 트랜스포머 모델 실습 (1)(2).ipynb
수정 사항 / Fix:
- vit_common.py로 중복 데이터/콜레이터/Trainer 코드 통합.
- Swin용 AutoImageProcessor를 일관되게 사용 (원본 10.13~10.18은 ViT processor를 혼용).

필요 패키지 / Required packages:
  uv pip install transformers

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/11_vision_transformer/03_swin_fashion_mnist.py --inspect-only
  uv run --no-sync python torch_lab/pytorch_step_by_step/11_vision_transformer/03_swin_fashion_mnist.py --epochs 3 --no-show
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

MODEL_ID = "microsoft/swin-tiny-patch4-window7-224"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    from transformers import AutoImageProcessor, SwinForImageClassification  # type: ignore

    train_sub, test_sub, classes, class_to_idx = load_fashion_mnist_subsets()
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    transform = build_image_transform(processor)

    def model_init(_=None):
        return SwinForImageClassification.from_pretrained(
            MODEL_ID,
            num_labels=len(classes),
            id2label={idx: lbl for lbl, idx in class_to_idx.items()},
            label2id=class_to_idx,
            ignore_mismatched_sizes=True,
        )

    loader = DataLoader(train_sub, batch_size=4, shuffle=True, collate_fn=make_collator(transform))
    batch = next(iter(loader))
    model = model_init()
    patch_emb, _ = model.swin.embeddings.patch_embeddings(batch["pixel_values"])
    w_msa = model.swin.encoder.layers[0].blocks[0]
    sw_msa = model.swin.encoder.layers[0].blocks[1]
    patch_merge = model.swin.encoder.layers[0].downsample

    w_out = w_msa(patch_emb, w_msa.input_resolution)[0]
    sw_out = sw_msa(w_out, sw_msa.input_resolution)[0]
    down_out = patch_merge(sw_out, patch_merge.input_resolution)
    print("image shape       :", tuple(batch["pixel_values"].shape))
    print("patch_emb shape   :", tuple(patch_emb.shape))
    print("W-MSA output      :", tuple(w_out.shape))
    print("SW-MSA output     :", tuple(sw_out.shape))
    print("PatchMerge output :", tuple(down_out.shape))
    if args.inspect_only:
        return

    trainer = build_trainer(model_init, "Swin-FashionMNIST", train_sub, test_sub, processor, args.epochs, args.batch_size)
    trainer.train()
    outputs = trainer.predict(test_sub)
    save_confusion_matrix(
        outputs.label_ids,
        outputs.predictions.argmax(axis=1),
        classes,
        OUTPUT_DIR / "11_swin_confusion_matrix.png",
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()

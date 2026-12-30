"""
08_transformer / 06_nsmc_bert_and_koelectra.py
원본 참고 / Original: 07_transformer/예제 7.15~7.17 BERT 모델 실습.ipynb,
                     예제 7.24~7.25 KoELECTRA 모델 실습.ipynb
병합 / Merged: 동일한 NSMC 미세조정 루프를 `--model bert|koelectra` 단일 스크립트로 통합.

필요 패키지 / Required packages:
  uv pip install transformers Korpora

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/08_transformer/06_nsmc_bert_and_koelectra.py --model bert
  uv run --no-sync python torch_lab/pytorch_step_by_step/08_transformer/06_nsmc_bert_and_koelectra.py --model koelectra
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch import optim

from hf_utils import (
    eval_seq_cls_epoch,
    make_cls_dataset,
    make_dataloader,
    print_model_tree,
    split_dataframe,
    train_seq_cls_epoch,
)

MODEL_DIR = Path(__file__).resolve().parent.parent / "outputs" / "models"

MODEL_REGISTRY = {
    "bert": ("bert-base-multilingual-cased", "BertForSequenceClassification.pt"),
    "koelectra": ("monologg/koelectra-base-v3-discriminator", "ElectraForSequenceClassification.pt"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODEL_REGISTRY.keys()), default="koelectra")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sample-size", type=int, default=20000)
    args = parser.parse_args()

    from Korpora import Korpora  # type: ignore
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore

    model_name, ckpt_name = MODEL_REGISTRY[args.model]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    corpus = Korpora.load("nsmc")
    df = pd.DataFrame(corpus.test).sample(args.sample_size, random_state=42)
    train_df, valid_df, test_df = split_dataframe(df, train_ratio=0.6, valid_ratio=0.2, random_state=42)
    print(f"Model: {model_name} | Split -> train={len(train_df)}, val={len(valid_df)}, test={len(test_df)}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, do_lower_case=False)
    train_loader = make_dataloader(make_cls_dataset(train_df, tokenizer, device), args.batch_size, shuffle=True)
    valid_loader = make_dataloader(make_cls_dataset(valid_df, tokenizer, device), args.batch_size, shuffle=False)
    test_loader = make_dataloader(make_cls_dataset(test_df, tokenizer, device), args.batch_size, shuffle=False)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)
    print_model_tree(model, max_depth=2)
    optimizer = optim.AdamW(model.parameters(), lr=1e-5, eps=1e-8)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    save_path = MODEL_DIR / ckpt_name
    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        tr_loss = train_seq_cls_epoch(model, optimizer, train_loader)
        va_loss, va_acc = eval_seq_cls_epoch(model, valid_loader)
        print(f"Epoch {epoch}/{args.epochs} | Train Loss: {tr_loss:.4f} | Val Loss: {va_loss:.4f} | Val Acc: {va_acc:.4f}")
        if va_loss < best_loss:
            best_loss = va_loss
            torch.save(model.state_dict(), save_path)

    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    te_loss, te_acc = eval_seq_cls_epoch(model, test_loader)
    print(f"Test Loss: {te_loss:.4f} | Test Acc: {te_acc:.4f}")


if __name__ == "__main__":
    main()

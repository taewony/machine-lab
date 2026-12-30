"""
08_transformer / 08_t5_summarization.py
원본 참고 / Original: 07_transformer/예제 7.26~7.30 T5 모델 실습.ipynb
수정 사항 / Fix:
- deprecated `pad_to_max_length=True` 제거 (`padding="max_length"` 사용).
- `np.split(df, ...)` -> `split_dataframe(df)` (iloc 기반).
- `torch.load(..., map_location=device, weights_only=True)` 적용.

필요 패키지 / Required packages:
  uv pip install transformers datasets sentencepiece

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/08_transformer/08_t5_summarization.py
"""

import argparse
from pathlib import Path

import torch
from torch import optim
from torch.utils.data import TensorDataset

from hf_utils import make_dataloader, split_dataframe

MODEL_DIR = Path(__file__).resolve().parent.parent / "outputs" / "models"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sample-size", type=int, default=5000)
    args = parser.parse_args()

    from datasets import load_dataset  # type: ignore
    from transformers import T5ForConditionalGeneration, T5Tokenizer  # type: ignore

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    news = load_dataset("argilla/news-summary", split="test")
    df = news.to_pandas().sample(args.sample_size, random_state=42)[["text", "prediction"]]
    df["text"] = "summarize: " + df["text"]
    df["prediction"] = df["prediction"].map(lambda x: x[0]["text"])
    train_df, valid_df, test_df = split_dataframe(df, 0.6, 0.2, random_state=42)

    tokenizer = T5Tokenizer.from_pretrained("t5-small")

    def make_ds(data):
        src = tokenizer(data.text.tolist(), padding="max_length", max_length=128, truncation=True, return_tensors="pt")
        tgt = tokenizer(data.prediction.tolist(), padding="max_length", max_length=128, truncation=True, return_tensors="pt")
        return TensorDataset(
            src["input_ids"].to(device),
            src["attention_mask"].to(device),
            tgt["input_ids"].to(device),
            tgt["attention_mask"].to(device),
        )

    train_loader = make_dataloader(make_ds(train_df), args.batch_size, shuffle=True)
    valid_loader = make_dataloader(make_ds(valid_df), args.batch_size, shuffle=False)
    test_loader = make_dataloader(make_ds(test_df), args.batch_size, shuffle=False)

    model = T5ForConditionalGeneration.from_pretrained("t5-small").to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-5, eps=1e-8)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    save_path = MODEL_DIR / "T5ForConditionalGeneration.pt"
    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for src_ids, src_mask, tgt_ids, _ in train_loader:
            labels = tgt_ids.clone()
            labels[labels == tokenizer.pad_token_id] = -100
            loss = model(input_ids=src_ids, attention_mask=src_mask, labels=labels).loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tr_loss += loss.item()
        tr_loss /= len(train_loader)

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for src_ids, src_mask, tgt_ids, _ in valid_loader:
                labels = tgt_ids.clone()
                labels[labels == tokenizer.pad_token_id] = -100
                va_loss += model(input_ids=src_ids, attention_mask=src_mask, labels=labels).loss.item()
        va_loss /= len(valid_loader)
        print(f"Epoch {epoch}/{args.epochs} | Train Loss: {tr_loss:.4f} | Val Loss: {va_loss:.4f}")
        if va_loss < best_loss:
            best_loss = va_loss
            torch.save(model.state_dict(), save_path)

    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    model.eval()
    with torch.no_grad():
        for src_ids, src_mask, tgt_ids, _ in test_loader:
            gen = model.generate(
                input_ids=src_ids,
                attention_mask=src_mask,
                max_new_tokens=64,
                num_beams=3,
                repetition_penalty=2.5,
                length_penalty=1.0,
                early_stopping=True,
            )
            for g, t in zip(gen[:3], tgt_ids[:3]):
                print("  Generated:", tokenizer.decode(g, skip_special_tokens=True))
                print("  Actual   :", tokenizer.decode(t, skip_special_tokens=True))
            break


if __name__ == "__main__":
    main()

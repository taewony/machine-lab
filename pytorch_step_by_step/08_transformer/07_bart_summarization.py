"""
08_transformer / 07_bart_summarization.py
원본 참고 / Original: 07_transformer/예제 7.18~7.23 BART 모델 실습.ipynb
수정 사항 / Fix:
- `np.split(df, ...)` -> `split_dataframe(df)` (iloc 기반).
- `get_datalodader` 오타 수정, `evaluate.load("rouge")`의 불필요한 tokenizer 인자 제거.
- `torch.load(..., map_location=device, weights_only=True)` 적용.

필요 패키지 / Required packages:
  uv pip install transformers datasets evaluate rouge_score absl-py

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/08_transformer/07_bart_summarization.py
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import optim
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import TensorDataset

from hf_utils import make_dataloader, print_model_tree, split_dataframe

MODEL_DIR = Path(__file__).resolve().parent.parent / "outputs" / "models"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--sample-size", type=int, default=5000)
    args = parser.parse_args()

    from datasets import load_dataset  # type: ignore
    import evaluate  # type: ignore
    from transformers import BartForConditionalGeneration, BartTokenizer, pipeline  # type: ignore

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    news = load_dataset("argilla/news-summary", split="test")
    df = news.to_pandas().sample(args.sample_size, random_state=42)[["text", "prediction"]]
    df["prediction"] = df["prediction"].map(lambda x: x[0]["text"])
    train_df, valid_df, test_df = split_dataframe(df, 0.6, 0.2, random_state=42)

    model_name = "facebook/bart-base"
    tokenizer = BartTokenizer.from_pretrained(model_name)

    def make_ds(data):
        tok = tokenizer(data.text.tolist(), padding="longest", truncation=True, max_length=1024, return_tensors="pt")
        labels = [tokenizer.encode(t, return_tensors="pt", truncation=True, max_length=128).squeeze(0) for t in data.prediction]
        labels_pad = pad_sequence(labels, batch_first=True, padding_value=-100)
        return TensorDataset(tok["input_ids"].to(device), tok["attention_mask"].to(device), labels_pad.to(device))

    train_loader = make_dataloader(make_ds(train_df), args.batch_size, shuffle=True)
    valid_loader = make_dataloader(make_ds(valid_df), args.batch_size, shuffle=False)
    test_loader = make_dataloader(make_ds(test_df), args.batch_size, shuffle=False)

    model = BartForConditionalGeneration.from_pretrained(model_name).to(device)
    print_model_tree(model, max_depth=2)
    optimizer = optim.AdamW(model.parameters(), lr=5e-5, eps=1e-8)
    rouge = evaluate.load("rouge")

    def calc_rouge2(logits_np: np.ndarray, labels_np: np.ndarray) -> float:
        preds = logits_np.argmax(axis=-1)
        labels_clean = np.where(labels_np != -100, labels_np, tokenizer.pad_token_id)
        dec_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        dec_refs = tokenizer.batch_decode(labels_clean, skip_special_tokens=True)
        return float(rouge.compute(predictions=dec_preds, references=dec_refs)["rouge2"])

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    save_path = MODEL_DIR / "BartForConditionalGeneration.pt"
    best_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for ids, mask, labels in train_loader:
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tr_loss += loss.item()
        tr_loss /= len(train_loader)

        model.eval()
        va_loss, va_r2 = 0.0, 0.0
        with torch.no_grad():
            for ids, mask, labels in valid_loader:
                out = model(input_ids=ids, attention_mask=mask, labels=labels)
                va_loss += out.loss.item()
                va_r2 += calc_rouge2(out.logits.detach().cpu().numpy(), labels.cpu().numpy())
        va_loss /= len(valid_loader)
        va_r2 /= len(valid_loader)
        print(f"Epoch {epoch}/{args.epochs} | Train Loss: {tr_loss:.4f} | Val Loss: {va_loss:.4f} | Val ROUGE-2: {va_r2:.4f}")
        if va_loss < best_loss:
            best_loss = va_loss
            torch.save(model.state_dict(), save_path)

    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    summarizer = pipeline(task="summarization", model=model, tokenizer=tokenizer, max_new_tokens=54, device=0 if device.type == "cuda" else -1)
    for i in range(min(3, len(test_df))):
        print(f"\n[Sample {i+1}]")
        print("  Target:", test_df.prediction.iloc[i])
        print("  Pred  :", summarizer(test_df.text.iloc[i])[0]["summary_text"])


if __name__ == "__main__":
    main()

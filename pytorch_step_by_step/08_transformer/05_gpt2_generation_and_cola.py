"""
08_transformer / 05_gpt2_generation_and_cola.py
원본 참고 / Original: 07_transformer/예제 7.09, 7.10, 7.11~7.14 GPT-2 모델 실습.ipynb
수정 사항 / Fix:
- 단종된 `torchtext.datasets.CoLA` 대신 Hugging Face `datasets`의 `nyu-mll/glue` ("cola") 사용.
- `torch.load`에 `map_location=device, weights_only=True` 적용.

필요 패키지 / Required packages:
  uv pip install transformers datasets

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/08_transformer/05_gpt2_generation_and_cola.py --mode generate
  uv run --no-sync python torch_lab/pytorch_step_by_step/08_transformer/05_gpt2_generation_and_cola.py --mode cola
"""

import argparse
from pathlib import Path

import torch
from torch import optim
from torch.utils.data import DataLoader

from hf_utils import eval_seq_cls_epoch, print_model_tree, train_seq_cls_epoch

MODEL_DIR = Path(__file__).resolve().parent.parent / "outputs" / "models"


def run_generation_demo() -> None:
    from transformers import GPT2LMHeadModel, pipeline  # type: ignore

    print("=== 1. GPT-2 Architecture ===")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    print_model_tree(model, max_depth=2)

    print("\n=== 2. Text Generation Pipeline ===")
    generator = pipeline(task="text-generation", model="gpt2")
    outputs = generator(
        "Machine learning is",
        max_new_tokens=20,
        num_return_sequences=3,
        pad_token_id=generator.tokenizer.eos_token_id,
    )
    for i, item in enumerate(outputs, 1):
        print(f"  [{i}] {item['generated_text']}")


def run_cola_finetune(epochs: int = 3, batch_size: int = 16) -> None:
    from datasets import load_dataset  # type: ignore
    from transformers import AutoTokenizer, GPT2ForSequenceClassification  # type: ignore

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = load_dataset("nyu-mll/glue", "cola")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    def collator(batch):
        texts = [row["sentence"] for row in batch]
        labels = torch.tensor([row["label"] for row in batch], dtype=torch.long, device=device)
        tok = tokenizer(texts, padding="longest", truncation=True, return_tensors="pt")
        return tok["input_ids"].to(device), tok["attention_mask"].to(device), labels

    train_loader = DataLoader(ds["train"], batch_size=batch_size, shuffle=True, collate_fn=collator)
    valid_loader = DataLoader(ds["validation"], batch_size=batch_size, collate_fn=collator)

    model = GPT2ForSequenceClassification.from_pretrained("gpt2", num_labels=2).to(device)
    model.config.pad_token_id = model.config.eos_token_id
    optimizer = optim.AdamW(model.parameters(), lr=5e-5)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    save_path = MODEL_DIR / "GPT2ForSequenceClassification.pt"
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        tr_loss = train_seq_cls_epoch(model, optimizer, train_loader)
        va_loss, va_acc = eval_seq_cls_epoch(model, valid_loader)
        print(f"Epoch {epoch}/{epochs} | Train Loss: {tr_loss:.4f} | Val Loss: {va_loss:.4f} | Val Acc: {va_acc:.4f}")
        if va_loss < best_loss:
            best_loss = va_loss
            torch.save(model.state_dict(), save_path)

    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    va_loss, va_acc = eval_seq_cls_epoch(model, valid_loader)
    print(f"Best Valid -> Loss: {va_loss:.4f}, Acc: {va_acc:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["generate", "cola"], default="generate")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if args.mode == "generate":
        run_generation_demo()
    else:
        run_cola_finetune(epochs=args.epochs)


if __name__ == "__main__":
    main()

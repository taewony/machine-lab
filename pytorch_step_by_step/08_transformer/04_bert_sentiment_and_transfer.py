"""
08_transformer / 04_bert_sentiment_and_transfer.py
원본 참고 / Original:
- 07_transformer/08_사전_학습된_bert...py
- 07_transformer/10_nlp_분야_bert_기반_감성_분석.py
- 07_transformer/12_연습1.py (연습3·연습4·연습6)
- 09_text_processing/12_실습_예제_4_transformer_기반_감성_분석_bert_활용.py
- 07_transformer/09_사전_학습된_resnet-18_모델_불러오기.py
- 07_transformer/11_이미지_분야_vision_transformer_사용.py

병합 / Merged: 4회 중복된 BERT 감성 분석 예제를 하나로 통합하고,
Feature Extraction vs Fine-Tuning 비교 및 사전학습 비전 모델(ResNet-18, ViT)을 정리했습니다.

필요 패키지 / Required packages:
  uv pip install transformers timm

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/08_transformer/04_bert_sentiment_and_transfer.py --mode bert
  uv run --no-sync python torch_lab/pytorch_step_by_step/08_transformer/04_bert_sentiment_and_transfer.py --mode vision
"""

import argparse
from pathlib import Path

from PIL import Image
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models, transforms


def demo_bert_sentiment_and_transfer() -> None:
    from transformers import BertForSequenceClassification, BertTokenizer  # type: ignore

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    print("=== 1. Pretrained BERT Sentiment Inference ===")
    model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2).to(device)
    model.eval()
    for sentence in ["This movie was fantastic!", "I really enjoyed this movie!"]:
        inputs = tokenizer(sentence, return_tensors="pt", truncation=True, padding=True).to(device)
        with torch.no_grad():
            pred = int(model(**inputs).logits.argmax(dim=1).item())
        print(f"  '{sentence}' -> predicted class: {pred} (random head until fine-tuned)")

    print("\n=== 2. Feature Extraction vs Fine-Tuning (Mini Demo) ===")
    sentences = ["I love this movie", "I hate this movie", "It was okay", "Fantastic film", "Terrible experience"]
    labels = torch.tensor([1, 0, 1, 1, 0])
    enc = tokenizer(sentences, padding=True, truncation=True, return_tensors="pt")
    loader = DataLoader(TensorDataset(enc["input_ids"], enc["attention_mask"], labels), batch_size=2, shuffle=True)

    def _run_train(title: str, freeze_backbone: bool) -> None:
        m = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2).to(device)
        if freeze_backbone:
            for p in m.bert.parameters():
                p.requires_grad = False
        opt = optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2e-5)
        m.train()
        print(f"  [{title}]")
        for epoch in range(2):
            last_loss = 0.0
            for ids, mask, y in loader:
                ids, mask, y = ids.to(device), mask.to(device), y.to(device)
                loss = m(input_ids=ids, attention_mask=mask, labels=y).loss
                opt.zero_grad()
                loss.backward()
                opt.step()
                last_loss = loss.item()
            print(f"    Epoch {epoch+1}: loss={last_loss:.4f}")

    _run_train("Feature Extraction (BERT frozen)", freeze_backbone=True)
    _run_train("Full Fine-Tuning", freeze_backbone=False)


def demo_vision_transfer(image_path: Path | None) -> None:
    print("\n=== 3. Pretrained ResNet-18 (Modern weights= API) ===")
    resnet18 = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    resnet18.fc = nn.Linear(resnet18.fc.in_features, 10)
    resnet18.eval()

    if image_path and image_path.exists():
        img = Image.open(image_path).convert("RGB")
    else:
        img = Image.new("RGB", (224, 224), color=(120, 150, 200))

    tf_resnet = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    with torch.no_grad():
        pred_r = int(resnet18(tf_resnet(img).unsqueeze(0)).argmax(dim=1).item())
    print(f"  ResNet-18 (10-class head) predicted class: {pred_r}")

    print("\n=== 4. Pretrained Vision Transformer (timm) ===")
    try:
        import timm  # type: ignore

        vit = timm.create_model("vit_base_patch16_224", pretrained=True).eval()
        tf_vit = transforms.Compose(
            [transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)]
        )
        with torch.no_grad():
            pred_v = int(vit(tf_vit(img).unsqueeze(0)).argmax(dim=1).item())
        print(f"  ViT predicted ImageNet class: {pred_v}")
    except ImportError:
        print("  timm not installed. Install with: uv pip install timm")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["bert", "vision", "both"], default="bert")
    parser.add_argument("--image", type=Path, default=None)
    args = parser.parse_args()
    if args.mode in ("bert", "both"):
        demo_bert_sentiment_and_transfer()
    if args.mode in ("vision", "both"):
        demo_vision_transfer(args.image)


if __name__ == "__main__":
    main()

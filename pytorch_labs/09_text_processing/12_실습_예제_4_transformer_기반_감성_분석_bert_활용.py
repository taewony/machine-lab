"""
학생 실습 파일
원본 노트북 셀: 98
실습 단위: 실습 예제 4: Transformer 기반 감성 분석 (BERT 활용)

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#실습 예제 4: Transformer 기반 감성 분석 (BERT 활용)
from transformers import BertTokenizer, BertForSequenceClassification
import torch

# 사전 훈련된 BERT 토크나이저와 모델 불러오기 (PyTorch 버전)
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model_bert = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)

# 감성 분석 예제 문장
sentence = "I really enjoyed this movie!"
inputs = tokenizer(sentence, return_tensors="pt", truncation=True, padding=True)

# 모델 예측
model_bert.eval()
with torch.no_grad():
    outputs = model_bert(**inputs)
    logits = outputs.logits
    predicted_class = torch.argmax(logits, dim=1)
print(f"BERT 기반 감성 분석 예측 클래스: {predicted_class.item()}")

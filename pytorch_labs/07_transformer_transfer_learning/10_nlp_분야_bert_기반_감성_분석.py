"""
학생 실습 파일
원본 노트북 셀: 81
실습 단위: NLP 분야: BERT 기반 감성 분석

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#NLP 분야: BERT 기반 감성 분석
# Notebook command (run in terminal if needed): pip install transformers

from transformers import BertTokenizer, BertForSequenceClassification
import torch

# 사전 학습된 BERT 토크나이저와 감성 분석용 분류 모델 불러오기
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)

# 감성 분석 예제 문장
sentence = "I really enjoyed this movie!"
inputs = tokenizer(sentence, return_tensors="pt", truncation=True, padding=True)

# 모델 예측
outputs = model(**inputs)
logits = outputs.logits
predicted_class = torch.argmax(logits, dim=1)
print(f"예측된 감성 클래스: {predicted_class.item()}")

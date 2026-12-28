"""
학생 실습 파일
원본 노트북 셀: 84
실습 단위: 연습1

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#연습1
import torch
import torch.nn.functional as F

def simple_self_attention(x):
    """
    x: [batch_size, seq_length, d_model] 형태의 입력 텐서
    """
    d_k = x.size(-1)
    # Query, Key, Value를 단순화를 위해 동일하게 사용
    Q, K, V = x, x, x
    scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))
    attention = F.softmax(scores, dim=-1)
    output = torch.matmul(attention, V)
    return output, attention

# 예시 입력: 배치 크기 1, 시퀀스 길이 4, d_model 3
x_example = torch.randn(1, 4, 3)
output, attention = simple_self_attention(x_example)
print("Self-Attention 출력:\n", output)
print("Attention 가중치:\n", attention)
# 각 Query 행의 합이 1인지 확인
print("Attention 행별 합계:\n", attention.sum(dim=-1))


#연습2
import torch
import torch.nn as nn

d_model = 8
num_heads = 2
# nn.MultiheadAttention는 입력 shape가 [seq_length, batch_size, d_model]이어야 합니다.
x = torch.randn(5, 1, d_model)  # 시퀀스 길이 5, 배치 크기 1, d_model=8

multihead_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads)
attn_output, attn_weights = multihead_attn(x, x, x)
print("Multi-Head Attention 출력 shape:", attn_output.shape)  # 예상: [5, 1, 8]
print("Attention 가중치 shape:", attn_weights.shape)         # 예상: [1, 5, 5]


#연습3
# Notebook command (run in terminal if needed): pip install transformers

from transformers import BertTokenizer, BertForSequenceClassification
import torch

# 사전 학습된 BERT 토크나이저와 분류 모델 불러오기
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)

# 감성 분석 예제 문장
sentence = "I really enjoyed this movie!"
inputs = tokenizer(sentence, return_tensors="pt", truncation=True, padding=True)

# 모델 예측
outputs = model(**inputs)
logits = outputs.logits
predicted_class = torch.argmax(logits, dim=1)
print("예측된 감성 클래스:", predicted_class.item())

#연습4
# Notebook command (run in terminal if needed): pip install timm

import torch
import timm
from torchvision import transforms
from PIL import Image

# Timm 라이브러리를 사용해 사전 학습된 ViT 모델 불러오기 (예: vit_base_patch16_224)
vit_model = timm.create_model('vit_base_patch16_224', pretrained=True)
vit_model.eval()

# 이미지 전처리: ViT 모델의 입력에 맞게 크기 조정 및 정규화
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# 예제 이미지 불러오기 (자신의 이미지 파일로 대체)
img = Image.open("example.jpg").convert("RGB")
img_t = transform(img)
img_t = img_t.unsqueeze(0)  # 배치 차원 추가

# 모델 예측
outputs = vit_model(img_t)
_, predicted = torch.max(outputs, 1)
print("Vision Transformer 예측 클래스:", predicted.item())

#연습5
'''
# Feature Extraction 예시
pretrained_model = load_pretrained_model()  # 사전 학습 모델 불러오기
freeze(pretrained_model)                    # 모델의 모든 파라미터 고정
classifier = initialize_classifier()        # 새로운 분류기 초기화
model = combine(pretrained_model, classifier)  # 두 모델 결합
train(model, feature_extraction=True)       # 분류기만 학습

# Fine-Tuning 예시
pretrained_model = load_pretrained_model()  # 사전 학습 모델 불러오기
# 일부 또는 전체 파라미터를 고정하지 않고 미세 조정
classifier = initialize_classifier()        # 새로운 분류기 초기화 (필요한 경우)
model = combine(pretrained_model, classifier)  # 두 모델 결합
train(model, fine_tuning=True)              # 전체 모델 또는 일부 레이어를 함께 학습
'''

#연습6
# Notebook command (run in terminal if needed): pip install transformers

from transformers import BertTokenizer, BertForSequenceClassification
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# 예시 데이터 생성 (실제 데이터셋 대신 간단한 샘플 사용)
sentences = ["I love this movie", "I hate this movie", "It was okay", "Fantastic film", "Terrible experience"]
labels = torch.tensor([1, 0, 1, 1, 0])  # 1: 긍정, 0: 부정

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
encoded_inputs = tokenizer(sentences, padding=True, truncation=True, return_tensors="pt")
dataset = TensorDataset(encoded_inputs['input_ids'], labels)
train_loader = DataLoader(dataset, batch_size=2, shuffle=True)

# Feature Extraction: 사전 학습된 BERT의 파라미터를 고정하고, 분류기만 학습
model_fe = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
for param in model_fe.bert.parameters():
    param.requires_grad = False
optimizer_fe = optim.Adam(model_fe.parameters(), lr=2e-5)

# Fine-Tuning: 사전 학습된 BERT 전체를 미세 조정
model_ft = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
optimizer_ft = optim.Adam(model_ft.parameters(), lr=2e-5)

def train_model(model, optimizer, epochs=3):
    model.train()
    for epoch in range(epochs):
        for input_ids, label in train_loader:
            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, labels=label)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

print("Feature Extraction Training:")
train_model(model_fe, optimizer_fe)
print("Fine-Tuning Training:")
train_model(model_ft, optimizer_ft)

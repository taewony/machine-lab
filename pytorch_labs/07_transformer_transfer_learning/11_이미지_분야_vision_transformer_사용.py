"""
학생 실습 파일
원본 노트북 셀: 82
실습 단위: 이미지 분야: Vision Transformer 사용

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#이미지 분야: Vision Transformer 사용
# Notebook command (run in terminal if needed): pip install timm

import torch
import timm
from torchvision import transforms
from PIL import Image

# Timm 라이브러리를 사용해 사전 학습된 ViT 모델 불러오기 (예: vit_base_patch16_224)
vit_model = timm.create_model('vit_base_patch16_224', pretrained=True)
vit_model.eval()

# 이미지 전처리: ViT 모델의 입력 크기(224x224)에 맞게 리사이즈하고 정규화
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# 예제 이미지 불러오기 (예시 파일 "example.jpg" 사용 - 자신의 이미지 파일로 대체 가능)
img = Image.open("example.jpg").convert("RGB")
img_t = transform(img)
img_t = img_t.unsqueeze(0)  # 배치 차원 추가

# 모델 예측
outputs = vit_model(img_t)
_, predicted = torch.max(outputs, 1)
print(f"Vision Transformer 예측 클래스: {predicted.item()}")

"""
학생 실습 파일
원본 노트북 셀: 80
실습 단위: 사전 학습된 ResNet-18 모델 불러오기

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image

# 사전 학습된 ResNet-18 모델 불러오기
resnet18 = models.resnet18(pretrained=True)

# 기존 분류기를 새로운 데이터셋에 맞게 교체 (예: 10개의 클래스 분류)
num_ftrs = resnet18.fc.in_features
resnet18.fc = nn.Linear(num_ftrs, 10)

# 모델 평가 모드 전환
resnet18.eval()

# 이미지 전처리: ResNet 모델의 입력에 맞게 크기 조정 및 정규화
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225])
])

# 예제 이미지 불러오기 (example.jpg 파일 필요)
img = Image.open("example.jpg").convert("RGB")
img_t = transform(img)
img_t = img_t.unsqueeze(0)  # 배치 차원 추가

# 모델 예측
outputs = resnet18(img_t)
_, predicted = torch.max(outputs, 1)
print(f"예측된 이미지 클래스: {predicted.item()}")

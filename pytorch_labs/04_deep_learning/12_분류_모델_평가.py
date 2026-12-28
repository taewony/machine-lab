"""
학생 실습 파일
원본 노트북 셀: 59
실습 단위: 분류 모델 평가

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#분류 모델 평가
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# 1. 모델 정의: SimpleMLP
# MNIST 이미지는 28x28 크기이므로, 입력 차원은 28*28 = 784입니다.
class SimpleMLP(nn.Module):
    def __init__(self):
        super(SimpleMLP, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(28*28, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        # x의 shape는 [batch_size, 1, 28, 28]이므로, 이를 [batch_size, 784]로 평탄화합니다.
        x = x.view(-1, 28*28)
        return self.fc(x)

# 2. 데이터 전처리: MNIST 데이터셋 준비
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))  # MNIST 평균 및 표준편차
])

train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset  = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_dataset, batch_size=64, shuffle=False)

# 3. 모델, 손실 함수, 옵티마이저 설정
model = SimpleMLP()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 4. 학습 루프: 5 에폭 동안 학습
num_epochs = 5
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for images, labels in train_loader:
        optimizer.zero_grad()              # 이전 기울기 초기화
        outputs = model(images)            # 순전파: 예측값 계산
        loss = criterion(outputs, labels)  # 손실 계산
        loss.backward()                    # 역전파: 기울기 계산
        optimizer.step()                   # 파라미터 업데이트
        total_loss += loss.item()
    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")

# 5. 평가 함수 정의 및 테스트 데이터셋 평가
def evaluate(model, data_loader):
    model.eval()  # 평가 모드로 전환
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in data_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = 100 * correct / total
    return accuracy

test_accuracy = evaluate(model, test_loader)
print(f"Test Accuracy: {test_accuracy:.2f}%")

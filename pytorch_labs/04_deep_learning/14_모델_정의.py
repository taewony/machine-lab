"""
학생 실습 파일
원본 노트북 셀: 62
실습 단위: 모델 정의

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# 모델 정의
class MNISTNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.network = nn.Sequential(
            nn.Linear(28*28, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64),    nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 10)
        )
    def forward(self, x):
        return self.network(self.flatten(x))

# 데이터 로드
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
train = datasets.MNIST('./data', train=True, download=True, transform=transform)
test  = datasets.MNIST('./data', train=False, transform=transform)
train_loader = torch.utils.data.DataLoader(train, batch_size=64, shuffle=True)
test_loader  = torch.utils.data.DataLoader(test,  batch_size=1000, shuffle=False)

# 학습
model     = MNISTNet()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
train_losses = []
model.train()
for _ in range(5):
    running = 0.0
    for data, target in train_loader:
        out = model(data)
        loss = criterion(out, target)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        running += loss.item()
    train_losses.append(running / len(train_loader))

# 틀린 예측 수집
wrong_images, wrong_preds, wrong_targets = [], [], []
model.eval()
with torch.no_grad():
    for data, target in test_loader:
        out   = model(data)
        preds = out.argmax(dim=1)
        mask  = preds != target
        idxs  = mask.nonzero().squeeze()
        for i in idxs:
            if len(wrong_images) >= 6: break
            wrong_images.append(data[i])
            wrong_preds.append(preds[i].item())
            wrong_targets.append(target[i].item())
    # 한 번에 6개 모이면 중단
    if len(wrong_images) >= 6:
        pass

# 틀린 예측 시각화
plt.figure(figsize=(10,4))
for i in range(len(wrong_images)):
    ax = plt.subplot(1,6,i+1)
    ax.imshow(wrong_images[i].squeeze(), cmap='gray')
    ax.axis('off')
    ax.set_title(f'실제:{wrong_targets[i]}\n예측:{wrong_preds[i]}', fontsize=10)
plt.suptitle("틀린 예측 사례", fontsize=14)
plt.tight_layout()
plt.show()

"""
학생 실습 파일
원본 노트북 셀: 66
실습 단위: 연습1

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#연습1
import torch
import torch.nn as nn
import torch.optim as optim

class LinearRegressionModel(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(LinearRegressionModel, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.linear(x)

# 데이터: y = 2x + 1
x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
y = 2 * x + 1

model = LinearRegressionModel(1, 1)
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

for epoch in range(100):
    optimizer.zero_grad()
    pred = model(x)
    loss = criterion(pred, y)
    loss.backward()
    optimizer.step()
    if (epoch+1) % 20 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

#연습2
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.Compose([
    transforms.RandomRotation(10),  # 최대 10도 회전
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

data_iter = iter(train_loader)
images, labels = next(data_iter)
print("배치 이미지의 shape:", images.shape)  # 예상: torch.Size([64, 1, 28, 28])

#연습3
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

class SimpleMLP(nn.Module):
    def __init__(self):
        super(SimpleMLP, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(28*28, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = x.view(-1, 28*28)
        return self.fc(x)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

model = SimpleMLP()
criterion = nn.CrossEntropyLoss()

def evaluate(model, data_loader):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in data_loader:
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = 100 * correct / total
    avg_loss = total_loss / len(data_loader)
    return accuracy, avg_loss

accuracy, avg_loss = evaluate(model, test_loader)
print("모델 정확도: {:.2f}%".format(accuracy))
print("평균 손실: {:.4f}".format(avg_loss))

#연습4
import matplotlib.pyplot as plt
import torch.optim as optim

learning_rates = [0.1, 0.01, 0.001, 0.0001]
final_losses = []

for lr in learning_rates:
    model = SimpleMLP()  # 모델 초기화
    optimizer = optim.Adam(model.parameters(), lr=lr)
    # 간단히 10 에폭 동안 학습 (실제 실험에서는 더 많은 에폭을 사용)
    for epoch in range(10):
        model.train()
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
    # 평가 후 최종 손실 기록
    _, loss_avg = evaluate(model, test_loader)
    final_losses.append(loss_avg)

plt.plot(learning_rates, final_losses, marker='o')
plt.xlabel("Learning Rate")
plt.ylabel("Final Loss")
plt.title("Learning Rate vs. Final Loss")
plt.xscale('log')
plt.show()


#연습5
import torch

# x에 대해 자동 미분 활성화
x = torch.tensor(2.0, requires_grad=True)
# 함수 계산: y = x^2 + 3x + 4
y = x**2 + 3*x + 4
# 역전파를 통해 기울기 계산
y.backward()
print("x에 대한 기울기:", x.grad)  # 예상 결과: tensor(7.)

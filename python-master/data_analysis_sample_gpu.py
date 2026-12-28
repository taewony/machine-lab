# =========================================================
# [통합] 데이터셋 구성 → 모델 정의 → 학습 → 평가 → 시각화
# =========================================================
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import matplotlib.pyplot as plt
import numpy as np

# --- 한글 폰트 설정 (Windows / macOS / Linux 대응) ---
import platform
if platform.system() == 'Windows':
    plt.rcParams['font.family'] = 'Malgun Gothic'
elif platform.system() == 'Darwin':
    plt.rcParams['font.family'] = 'AppleGothic'
else:
    # 리눅스: 나눔고딕 등이 설치되어 있다고 가정
    plt.rcParams['font.family'] = 'NanumGothic'
plt.rcParams['axes.unicode_minus'] = False   # 마이너스 부호 깨짐 방지

# --- 연산 장치 선택: GPU가 있으면 GPU, 없으면 CPU ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'사용 장치: {device}')
if device.type == 'cuda':
    print(f'GPU 이름: {torch.cuda.get_device_name(0)}')


# =========================================================
# [프로그램 3-1] 데이터셋과 데이터로더 구성
# =========================================================
class SimpleDataset(Dataset):
    def __init__(self, seed=0):
        torch.manual_seed(seed)
        self.X = torch.randn(200, 2)                        # 입력 (200 × 2)
        self.y = (self.X[:, 0] + self.X[:, 1] > 0).long()   # 이진 라벨

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

dataset = SimpleDataset()
loader = DataLoader(dataset, batch_size=16, shuffle=True)


# =========================================================
# [프로그램 3-2] 모델, 손실 함수, 최적화 알고리즘 정의
# =========================================================
torch.manual_seed(42)   # 모델 초기화 재현성 확보

model = nn.Sequential(
    nn.Linear(2, 4),
    nn.ReLU(),
    nn.Linear(4, 1),
    nn.Sigmoid()
).to(device)              # 모델 파라미터를 장치로 이동 (optimizer 생성 전에)

criterion = nn.BCELoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)


# =========================================================
# [프로그램 3-3] 학습 루프 + 에포크별 지표 기록
# =========================================================
num_epochs = 10

# --- 시각화용 기록 변수 ---
history = {
    'loss': [],        # 에포크 평균 손실
    'acc': [],         # 에포크 훈련 정확도
}
best_state = None      # 가장 손실이 낮았던 파라미터 저장용
best_loss = float('inf')

# 평가에 쓸 전체 데이터는 한 번만 장치로 옮긴다
X_all = dataset.X.to(device)
y_all = dataset.y.to(device)

def evaluate_accuracy(model, X, y):
    """주어진 데이터에 대한 정확도를 계산하는 헬퍼 함수"""
    model.eval()
    with torch.no_grad():
        preds = (model(X).squeeze(1) > 0.5).long()
        acc = (preds == y).float().mean().item()
    model.train()
    return acc

for epoch in range(num_epochs):
    model.train()               # 학습 모드 (원본에는 없지만 명시적으로)
    epoch_loss = 0.0

    for X_batch, y_batch in loader:
        # 입력과 정답은 모델과 같은 장치에 있어야 한다
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        optimizer.zero_grad()                              # 1) 기울기 초기화
        outputs = model(X_batch).squeeze(1)                # 2) 순전파
        loss = criterion(outputs, y_batch.float())         # 3) 손실 계산
        loss.backward()                                    # 4) 기울기 계산
        optimizer.step()                                   # 5) 파라미터 업데이트

        epoch_loss += loss.item()

    # --- 에포크 단위 지표 집계 ---
    avg_loss = epoch_loss / len(loader)                    # 배치 평균의 평균
    train_acc = evaluate_accuracy(model, X_all, y_all)

    history['loss'].append(avg_loss)
    history['acc'].append(train_acc)

    # 최적 파라미터 저장 (early stopping의 기초)
    if avg_loss < best_loss:
        best_loss = avg_loss
        best_state = copy.deepcopy(model.state_dict())

    print(f"Epoch {epoch+1:2d}: Loss = {avg_loss:.4f}, Acc = {train_acc:.4f}")

# 가장 손실이 낮았던 파라미터로 복원
model.load_state_dict(best_state)


# =========================================================
# [프로그램 3-4] 학습된 모델 평가
# =========================================================
with torch.no_grad():
    probs = model(X_all).squeeze(1)                 # 확률값 (N,)
    preds = (probs > 0.5).long()
    accuracy = (preds == y_all).float().mean().item()

print(f"\nFinal Training accuracy: {accuracy:.4f}")


# =========================================================
# [프로그램 3-5] 학습 결과 시각화
# =========================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('학습 결과 요약', fontsize=16, fontweight='bold')

# --- (1) 에포크별 손실 곡선 ---
ax = axes[0, 0]
ax.plot(range(1, num_epochs + 1), history['loss'],
        marker='o', color='crimson', linewidth=2)
ax.set_title('에포크별 평균 손실 (Loss)')
ax.set_xlabel('Epoch')
ax.set_ylabel('BCE Loss')
ax.grid(True, alpha=0.3)

# --- (2) 에포크별 정확도 곡선 ---
ax = axes[0, 1]
ax.plot(range(1, num_epochs + 1), history['acc'],
        marker='s', color='steelblue', linewidth=2)
ax.set_title('에포크별 훈련 정확도 (Accuracy)')
ax.set_xlabel('Epoch')
ax.set_ylabel('Accuracy')
ax.set_ylim(0, 1.05)
ax.grid(True, alpha=0.3)

# --- (3) 결정 경계 (Decision Boundary) ---
# 2차원 입력 공간 전체에 대해 예측 확률을 계산해 등고선으로 표현
ax = axes[1, 0]
xx, yy = np.meshgrid(
    np.linspace(dataset.X[:, 0].min() - 0.5, dataset.X[:, 0].max() + 0.5, 300),
    np.linspace(dataset.X[:, 1].min() - 0.5, dataset.X[:, 1].max() + 0.5, 300)
)
grid = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32, device=device)
with torch.no_grad():
    zz = model(grid).squeeze(1).cpu().numpy().reshape(xx.shape)   # NumPy는 CPU 메모리만 사용

contour = ax.contourf(xx, yy, zz, levels=20, cmap='RdBu_r', alpha=0.7)
ax.contour(xx, yy, zz, levels=[0.5], colors='black', linewidths=2)  # 결정 경계선

scatter = ax.scatter(dataset.X[:, 0].numpy(), dataset.X[:, 1].numpy(),
                     c=dataset.y.numpy(), cmap='RdBu_r',
                     edgecolors='k', s=40)
ax.set_title(f'결정 경계 (Accuracy = {accuracy:.3f})')
ax.set_xlabel('x₁')
ax.set_ylabel('x₂')
plt.colorbar(contour, ax=ax, label='P(y=1)')

# --- (4) 예측 확률 분포 (클래스별 히스토그램) ---
ax = axes[1, 1]
probs_np = probs.cpu().numpy()
y_np = y_all.cpu().numpy()
ax.hist(probs_np[y_np == 0], bins=20, alpha=0.6, label='실제 클래스 0',
        color='blue', edgecolor='k')
ax.hist(probs_np[y_np == 1], bins=20, alpha=0.6, label='실제 클래스 1',
        color='red', edgecolor='k')
ax.axvline(0.5, color='black', linestyle='--', linewidth=2, label='임계값 0.5')
ax.set_title('예측 확률 분포')
ax.set_xlabel('P(y=1)')
ax.set_ylabel('샘플 수')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_results.png', dpi=120, bbox_inches='tight')
plt.show()
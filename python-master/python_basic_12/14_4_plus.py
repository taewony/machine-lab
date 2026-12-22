#!/usr/bin/env python
# coding: utf-8

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------
# 재현성을 위한 시드 고정 (Keras의 random_state와 유사한 역할)
# ------------------------------------------------------------
torch.manual_seed(0)
np.random.seed(0)

# ============================================================
# 1. 데이터 수집하기
# scikit-learn 내장 diabetes 데이터셋
# 442명의 환자, 10개 특성, 1개의 회귀 타겟(당뇨병 진행 정도)
# ============================================================
diabetes = datasets.load_diabetes()

print('diabetes 키:', diabetes.keys())
print(diabetes['data'].shape, diabetes['target'].shape)  # (442, 10) (442,)

# ============================================================
# 2. 데이터 전처리하기
# ============================================================
# 학습/테스트 분리
X_train, X_test, y_train, y_test = train_test_split(
    diabetes['data'], diabetes['target'], random_state=0
)
print(X_train.shape, y_train.shape)
print(X_test.shape, y_test.shape)

# 표준화 (평균 0, 표준편차 1)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)   # fit은 학습 데이터에만
X_test = scaler.transform(X_test)         # 테스트에는 transform만

# ------------------------------------------------------------
# numpy → torch.Tensor 변환
# - 입력 X: (N, 10) → float32
# - 타겟 y: (N,) → (N, 1)로 reshape (Linear 출력 차원과 맞추기 위함)
# ------------------------------------------------------------
X_train_t = torch.tensor(X_train, dtype=torch.float32)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
y_test_t = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

# ============================================================
# 3. 모델 생성하기
# Keras의 Sequential + Dense 3층을 nn.Module로 구현
#   Dense(16, relu) → Dense(16, relu) → Dense(1)
# ============================================================
class DiabetesModel(nn.Module):
    def __init__(self, input_dim=10):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 16)   # 입력 10 → 은닉 16
        self.fc2 = nn.Linear(16, 16)          # 은닉 16 → 은닉 16
        self.fc3 = nn.Linear(16, 1)           # 은닉 16 → 출력 1 (회귀)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)                    # 마지막 층은 활성화 없음

model = DiabetesModel()

# ------------------------------------------------------------
# 손실함수와 옵티마이저
# Keras: compile(optimizer='adam', loss='mse', metrics=['mae'])
#   → Adam 기본 lr=0.001, MSE 손실, MAE는 평가 지표
# ------------------------------------------------------------
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ============================================================
# 4. 모델 학습하기 (Keras의 fit()에 해당)
# ------------------------------------------------------------
# - epochs=50, batch_size=2
# - Keras fit()은 기본적으로 shuffle=True이므로 여기서도 매 epoch 셔플
# - validation_data와 동일하게 매 epoch 테스트셋 손실을 기록
# ============================================================
EPOCHS = 50
BATCH_SIZE = 2
N = X_train_t.shape[0]

train_losses = []
val_losses = []

for epoch in range(EPOCHS):
    # ---------- 학습 모드 ----------
    model.train()

    # 매 epoch 셔플 (Keras fit의 shuffle=True 대응)
    perm = torch.randperm(N)
    X_shuf = X_train_t[perm]
    y_shuf = y_train_t[perm]

    epoch_loss = 0.0

    for i in range(0, N, BATCH_SIZE):
        xb = X_shuf[i:i + BATCH_SIZE]
        yb = y_shuf[i:i + BATCH_SIZE]

        optimizer.zero_grad()          # 이전 배치의 gradient 초기화
        pred = model(xb)               # 순전파
        loss = criterion(pred, yb)     # MSE 손실
        loss.backward()                # 역전파
        optimizer.step()               # 파라미터 업데이트

        # 배치 크기를 가중치로 누적 (평균 계산용)
        epoch_loss += loss.item() * xb.size(0)

    epoch_loss /= N                    # epoch 평균 train MSE
    train_losses.append(epoch_loss)

    # ---------- 평가 모드 (검증) ----------
    model.eval()
    with torch.no_grad():              # gradient 계산 비활성화
        val_pred = model(X_test_t)
        val_loss = criterion(val_pred, y_test_t).item()
    val_losses.append(val_loss)

    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(f'Epoch {epoch+1:3d}/{EPOCHS} - '
              f'train_loss: {epoch_loss:.4f}, val_loss: {val_loss:.4f}')

# ============================================================
# 5. 모델 평가하기
# Keras의 model.evaluate()에 해당 (MSE + MAE 반환)
# ============================================================
def evaluate(model, X, y):
    """모델의 MSE와 MAE를 반환 (Keras evaluate의 [loss, mae] 대응)"""
    model.eval()
    with torch.no_grad():
        pred = model(X)
        mse = criterion(pred, y).item()
        mae = torch.mean(torch.abs(pred - y)).item()
    return mse, mae

train_mse, train_mae = evaluate(model, X_train_t, y_train_t)
test_mse, test_mae = evaluate(model, X_test_t, y_test_t)

print(f'Train [MSE, MAE]: [{train_mse:.4f}, {train_mae:.4f}]')
print(f'Test  [MSE, MAE]: [{test_mse:.4f}, {test_mae:.4f}]')

# ============================================================
# 6. 학습 곡선 시각화
# Keras의 history.history['loss'] / ['val_loss']에 해당
# ============================================================
epochs_range = np.arange(1, EPOCHS + 1)

plt.figure(figsize=(5, 3))
plt.plot(epochs_range, train_losses, label='Training loss')
plt.plot(epochs_range, val_losses, label='Validation loss')
plt.xlabel('Epoch')
plt.legend()
plt.show()
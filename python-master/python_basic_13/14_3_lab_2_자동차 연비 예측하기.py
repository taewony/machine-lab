#!/usr/bin/env python
# coding: utf-8

# CODE 14-24 (PyTorch 버전)
# seaborn 내장 mpg 데이터셋으로 자동차 연비(mpg)를 예측하는 회귀 문제

import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------
# 재현성을 위한 시드 고정
# ------------------------------------------------------------
torch.manual_seed(0)
np.random.seed(0)

# ============================================================
# 1. 데이터 수집하기
# ============================================================
mpg = sns.load_dataset('mpg')
print(mpg.head())

# ============================================================
# 2. 데이터 전처리하기
# ============================================================
# 결측치 확인 및 제거 (horsepower 컬럼에 결측치 존재)
mpg.isnull().sum()
mpg = mpg.dropna()

# 타겟(mpg) 분리
target = mpg.pop('mpg')

# 문자열/범주형 컬럼(origin, name) 제거 → 남은 6개 수치형 특성
# (cylinders, displacement, horsepower, weight, acceleration, model_year)
data = mpg.drop(columns=['origin', 'name'])
print(data.head())

# 학습/테스트 분리
X_train, X_test, y_train, y_test = train_test_split(
    data, target, random_state=0
)
print(X_train.shape, y_train.shape)
print(X_test.shape, y_test.shape)

# 표준화 (평균 0, 표준편차 1)
# fit은 학습 데이터에만, transform은 테스트에도
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ------------------------------------------------------------
# numpy → torch.Tensor 변환
# - 입력 X: (N, 6) → float32
# - 타겟 y: (N,) → (N, 1)로 reshape
#   (모델의 최종 출력이 (N, 1)이므로 shape를 맞춰야 함)
# ------------------------------------------------------------
X_train_t = torch.tensor(X_train, dtype=torch.float32)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_train_t = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1)
y_test_t = torch.tensor(y_test.values, dtype=torch.float32).view(-1, 1)

# ============================================================
# 3. 모델 생성하기
# Keras: Dense(64, relu, input_dim=6) → Dense(64, relu) → Dense(1)
# ============================================================
class MPGModel(nn.Module):
    def __init__(self, input_dim=6):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64)   # 입력 6 → 은닉 64
        self.fc2 = nn.Linear(64, 64)          # 은닉 64 → 은닉 64
        self.fc3 = nn.Linear(64, 1)           # 은닉 64 → 출력 1 (회귀)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)                    # 마지막 층은 활성화 없음

model = MPGModel()

# ------------------------------------------------------------
# 손실함수와 옵티마이저
# Keras: compile(optimizer='adam', loss='mse', metrics=['mae'])
# ------------------------------------------------------------
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ============================================================
# 4. 모델 학습하기 (Keras의 fit()에 해당)
# - epochs=100
# - batch_size 미지정 → Keras 기본값 32
# - validation_data=(X_test, y_test) → 매 epoch 검증 손실 기록
# ============================================================
EPOCHS = 100
BATCH_SIZE = 32
N = X_train_t.shape[0]

train_losses = []
val_losses = []

for epoch in range(EPOCHS):
    # ---------- 학습 모드 ----------
    model.train()

    # 매 epoch 셔플 (Keras fit의 shuffle=True 기본 동작)
    perm = torch.randperm(N)
    X_shuf = X_train_t[perm]
    y_shuf = y_train_t[perm]

    epoch_loss = 0.0

    for i in range(0, N, BATCH_SIZE):
        xb = X_shuf[i:i + BATCH_SIZE]
        yb = y_shuf[i:i + BATCH_SIZE]

        optimizer.zero_grad()          # gradient 초기화
        pred = model(xb)               # 순전파
        loss = criterion(pred, yb)     # MSE 손실
        loss.backward()                # 역전파
        optimizer.step()               # 파라미터 업데이트

        epoch_loss += loss.item() * xb.size(0)

    epoch_loss /= N                    # epoch 평균 train MSE
    train_losses.append(epoch_loss)

    # ---------- 평가 모드 (검증) ----------
    model.eval()
    with torch.no_grad():
        val_pred = model(X_test_t)
        val_loss = criterion(val_pred, y_test_t).item()
    val_losses.append(val_loss)

    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f'Epoch {epoch+1:3d}/{EPOCHS} - '
              f'train_loss: {epoch_loss:.4f}, val_loss: {val_loss:.4f}')

# ============================================================
# 5. 모델 평가하기
# Keras의 model.evaluate()에 해당 (MSE + MAE 반환)
# ============================================================
def evaluate(model, X, y):
    """모델의 MSE와 MAE 반환 (Keras evaluate의 [loss, mae] 대응)"""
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
# Keras: history.history['loss'], history.history['val_loss'] 대응
# ============================================================
epochs_range = np.arange(1, EPOCHS + 1)
plt.figure(figsize=(5, 3))
plt.plot(epochs_range, train_losses, label='Training loss')
plt.plot(epochs_range, val_losses, label='Validation loss')
plt.xlabel('Epoch')
plt.legend()
plt.show()

# ============================================================
# 7. 예측 결과 시각화
# Keras: model.predict(X_test) 대응
# ============================================================
model.eval()
with torch.no_grad():
    y_pred_t = model(X_test_t)                     # (N, 1) 텐서

# numpy로 변환 + 1D로 flatten
y_pred = y_pred_t.numpy().flatten()
y_real = y_test_t.numpy().flatten()

ind = np.arange(len(y_pred))
plt.figure(figsize=(6, 3))
plt.plot(ind, y_pred, label='pred')
plt.plot(ind, y_real, label='real')
plt.ylabel('MPG')
plt.legend()
plt.show()
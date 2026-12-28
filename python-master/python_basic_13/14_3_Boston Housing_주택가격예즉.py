#!/usr/bin/env python
# coding: utf-8

# CODE 14-14 ~ 14-23 (PyTorch 버전)
# Boston Housing 데이터셋으로 주택 가격(중위값)을 예측하는 회귀 문제

# StandardScaler는 각 특성(feature)을 평균 0, 표준편차 1로 표준화(standardization) 해주는 전처리 도구

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------
# 재현성 시드 고정
# ------------------------------------------------------------
torch.manual_seed(0)
np.random.seed(0)

# ============================================================
# CODE 14-14: 데이터 수집하기
# ------------------------------------------------------------
# 원본 Keras의 `boston_housing.load_data()`는 최근 deprecated 되었으므로
# sklearn의 fetch_openml로 동일한 데이터셋(Boston, 506 샘플)을 로드
# ------------------------------------------------------------
boston = fetch_openml(name='boston', version=1, as_frame=False, parser='auto')
X = boston.data.astype(np.float32)      # (506, 13)
y = boston.target.astype(np.float32)    # (506,)

# Keras load_data()와 동일한 분할 (train 404 / test 102) 재현
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=102, random_state=42
)

# ============================================================
# CODE 14-15: 데이터 shape 확인
# ============================================================
print(X_train.shape, y_train.shape)   # (404, 13) (404,)
print(X_test.shape, y_test.shape)     # (102, 13) (102,)

# ============================================================
# CODE 14-16: 샘플 하나 확인
# ============================================================
print(X_train[0])
print(y_train[0])

# ============================================================
# CODE 14-17: 데이터 전처리 (표준화)
# ============================================================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)   # fit은 학습 데이터에만
X_test = scaler.transform(X_test)         # 테스트에는 transform만

# ------------------------------------------------------------
# numpy → torch.Tensor 변환
# - 입력 X: (N, 13) → float32
# - 타겟 y: (N,) → (N, 1)로 reshape (모델 출력 (N,1)과 shape 맞춤)
# ------------------------------------------------------------
X_train_t = torch.tensor(X_train, dtype=torch.float32)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
y_test_t = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

# ------------------------------------------------------------
# Keras의 `validation_split=0.25` 재현
# - 학습 데이터(X_train)의 25%를 검증용으로 분리
# - fit() 이후 evaluate(X_train, y_train)는 "전체" X_train 기준
# ------------------------------------------------------------
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train_t, y_train_t, test_size=0.25, random_state=0
)

# ============================================================
# CODE 14-18: 모델 생성하기
# Keras: Dense(64, relu, input_dim=13) → Dense(64, relu) → Dense(1)
# ============================================================
class BostonModel(nn.Module):
    def __init__(self, input_dim=13):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64)   # 입력 13 → 은닉 64
        self.fc2 = nn.Linear(64, 64)          # 은닉 64 → 은닉 64
        self.fc3 = nn.Linear(64, 1)           # 은닉 64 → 출력 1 (회귀)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)                    # 마지막 층은 활성화 없음

model = BostonModel()

# ============================================================
# CODE 14-19: 손실함수 + 옵티마이저
# Keras: compile(optimizer='adam', loss='mse', metrics=['mae'])
# ============================================================
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ============================================================
# CODE 14-20: 모델 학습하기
# Keras: fit(epochs=50, batch_size=16, validation_split=0.25)
# ============================================================
EPOCHS = 50
BATCH_SIZE = 16
N = X_tr.shape[0]     # 검증 제외한 학습 데이터 수 (≈ 303)

train_losses = []     # history.history['loss']
val_losses = []       # history.history['val_loss']

for epoch in range(EPOCHS):
    # ---------- 학습 ----------
    model.train()

    # 매 epoch 셔플 (Keras fit의 shuffle=True 기본 동작)
    perm = torch.randperm(N)
    X_shuf = X_tr[perm]
    y_shuf = y_tr[perm]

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

    # ---------- 검증 ----------
    model.eval()
    with torch.no_grad():
        val_pred = model(X_val)
        val_loss = criterion(val_pred, y_val).item()
    val_losses.append(val_loss)

    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f'Epoch {epoch+1:3d}/{EPOCHS} - '
              f'train_loss: {epoch_loss:.4f}, val_loss: {val_loss:.4f}')

# ============================================================
# CODE 14-21: 모델 평가하기
# Keras: model.evaluate() → [loss, mae]
# ------------------------------------------------------------
# 주의: Keras의 evaluate(X_train, y_train)은 검증 분리 이전의
#       "전체" X_train(404개)를 기준으로 평가함. 여기서도 동일.
# ============================================================
def evaluate(model, X, y):
    """모델의 MSE와 MAE 반환 (Keras evaluate의 [loss, mae] 대응)"""
    model.eval()
    with torch.no_grad():
        pred = model(X)
        mse = criterion(pred, y).item()
        mae = torch.mean(torch.abs(pred - y)).item()
    return mse, mae

print(f'Train [MSE, MAE]: {evaluate(model, X_train_t, y_train_t)}')
print(f'Test  [MSE, MAE]: {evaluate(model, X_test_t, y_test_t)}')

# ============================================================
# CODE 14-22: 학습 곡선 시각화
# Keras: history.history['loss'], history.history['val_loss']
# ============================================================
epochs = np.arange(1, EPOCHS + 1)

plt.figure(figsize=(5, 3))
plt.plot(epochs, train_losses, label='Training loss')
plt.plot(epochs, val_losses, label='Validation loss')
plt.xlabel('Epoch')
plt.legend()
plt.show()

# ============================================================
# CODE 14-23: 예측 결과 시각화
# Keras: model.predict(X_test)
# ============================================================
model.eval()
with torch.no_grad():
    y_pred_t = model(X_test_t)                     # (N, 1) 텐서

y_pred = y_pred_t.numpy().flatten()               # numpy 1D
y_real = y_test_t.numpy().flatten()               # numpy 1D

ind = np.arange(len(y_pred))
plt.figure(figsize=(6, 3))
plt.plot(ind, y_pred, label='pred')
plt.plot(ind, y_real, label='real')
plt.ylabel('house price')
plt.legend()
plt.show()
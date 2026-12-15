#!/usr/bin/env python
# coding: utf-8

# 코드 14-24

# In[ ]:


import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import numpy as np
import matplotlib.pyplot as plt

# In[ ]:


# 데이터 수집하기
mpg = sns.load_dataset('mpg')
display(mpg.head())

# In[ ]:


# 데이터 전처리하기
mpg.isnull().sum()
mpg = mpg.dropna()
target = mpg.pop('mpg')
data = mpg.drop(columns=['origin', 'name'])
display(data.head())

X_train, X_test, y_train, y_test = train_test_split(data, target, random_state=0)
print(X_train.shape, y_train.shape)
print(X_test.shape, y_test.shape)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# In[ ]:


# 모델 생성하기
model = Sequential()
model.add(Dense(64, activation='relu', input_dim=6))
model.add(Dense(64, activation='relu'))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mse', metrics=['mae'])
history = model.fit(X_train, y_train, epochs=100, validation_data=(X_test, y_test))

# In[ ]:


# 모델 평가하기
print(model.evaluate(X_train, y_train))
print(model.evaluate(X_test, y_test))

epochs = np.arange(1, len(history.history['loss']) + 1)
plt.figure(figsize=(5,3))
plt.plot(epochs, history.history['loss'], label='Training loss')
plt.plot(epochs, history.history['val_loss'], label='Validation loss')
plt.xlabel('Epoch')
plt.legend()
plt.show()

# In[ ]:


y_pred = model.predict(X_test)
ind = np.arange(len(y_pred))
plt.figure(figsize=(6,3))
plt.plot(ind, y_pred, label='pred')
plt.plot(ind, y_test, label='real')
plt.ylabel('MPG')
plt.legend()
plt.show()

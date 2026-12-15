#!/usr/bin/env python
# coding: utf-8

# 코드 14-14

# In[ ]:


from tensorflow.keras.datasets import boston_housing

(X_train, y_train), (X_test, y_test) = boston_housing.load_data()

# 코드 14-15

# In[ ]:


print(X_train.shape, y_train.shape)
print(X_test.shape, y_test.shape)

# 코드 14-16

# In[ ]:


print(X_train[0])
print(y_train[0])

# 코드 14-17

# In[ ]:


from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 코드 14-18

# In[ ]:


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

model = Sequential()
model.add(Dense(64, activation='relu', input_dim=13))
model.add(Dense(64, activation='relu'))
model.add(Dense(1))

# 코드 14-19

# In[ ]:


model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# 코드 14-20

# In[ ]:


history = model.fit(X_train, y_train, epochs=50, batch_size=16, validation_split=0.25)

# 코드 14-21

# In[ ]:


print(model.evaluate(X_train, y_train))
print(model.evaluate(X_test, y_test))

# 코드 14-22

# In[ ]:


import numpy as np
import matplotlib.pyplot as plt

epochs = np.arange(1, len(history.history['loss']) + 1)

plt.figure(figsize=(5,3))
plt.plot(epochs, history.history['loss'], label='Training loss')
plt.plot(epochs, history.history['val_loss'], label='Validation loss')
plt.xlabel('Epoch')
plt.legend()
plt.show()

# 코드 14-23

# In[ ]:


y_pred = model.predict(X_test)
ind = np.arange(len(y_pred))

plt.figure(figsize=(6,3))
plt.plot(ind, y_pred, label='pred')
plt.plot(ind, y_test, label='real')
plt.ylabel('house price')
plt.legend()
plt.show()

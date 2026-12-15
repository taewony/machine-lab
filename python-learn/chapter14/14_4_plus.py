#!/usr/bin/env python
# coding: utf-8

# 1. 데이터 수집하기

# In[ ]:


from sklearn import datasets
diabetes = datasets.load_diabetes()

# In[ ]:


print('diabetes 키:', diabetes.keys())

# In[ ]:


print(diabetes['data'].shape, diabetes['target'].shape)

# 2. 데이터 전처리하기

# In[ ]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(diabetes['data'],\
                                             diabetes['target'], random_state=0)
print(X_train.shape, y_train.shape)
print(X_test.shape, y_test.shape)

# In[ ]:


from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 3. 모델 생성하기

# In[ ]:


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

model = Sequential()
model.add(Dense(16, activation='relu', input_dim=10))
model.add(Dense(16, activation='relu'))
model.add(Dense(1))

# In[ ]:


model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# In[ ]:


history = model.fit(X_train, y_train, epochs=50, batch_size=2,\
                    validation_data=(X_test, y_test))

# 4. 모델 평가하기

# In[ ]:


print(model.evaluate(X_train, y_train))
print(model.evaluate(X_test, y_test))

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

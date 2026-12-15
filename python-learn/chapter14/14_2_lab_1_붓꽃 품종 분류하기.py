#!/usr/bin/env python
# coding: utf-8

# 코드 14-13

# In[ ]:


from sklearn import datasets
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import numpy as np
import matplotlib.pyplot as plt

# In[ ]:


# 데이터 수집하기
iris = datasets.load_iris()
print(iris['data'][:5])
print(iris['target'][:5])

# In[ ]:


# 데이터 전처리하기
X_train, X_test, y_train, y_test = train_test_split(iris['data'], iris['target'],\
                                                    random_state=0)
print(X_train.shape, y_train.shape)
print(X_test.shape, y_test.shape)


# In[ ]:


# 모델 생성하기
model = Sequential()
model.add(Dense(64, activation='relu', input_dim=4))
model.add(Dense(64, activation='relu'))
model.add(Dense(3, activation='softmax'))

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy',\
              metrics=['accuracy'])
history = model.fit(X_train, y_train, epochs=50, validation_data=(X_test, y_test))

# In[ ]:


# 모델 평가하기
print(model.evaluate(X_train, y_train))
print(model.evaluate(X_test, y_test))

epochs = np.arange(1, len(history.history['loss']) + 1)
plt.figure(figsize=(7,4))
plt.plot(epochs, history.history['loss'], label='Training loss')
plt.plot(epochs, history.history['val_loss'], label='Validation loss')
plt.plot(epochs, history.history['accuracy'], label='Training acc')
plt.plot(epochs, history.history['val_accuracy'], label='Validation acc')
plt.xlabel('Epoch')
plt.legend()
plt.show()

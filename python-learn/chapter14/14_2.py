#!/usr/bin/env python
# coding: utf-8

# 코드 14-1

# In[ ]:


import pandas as pd

df = pd.read_csv('diabetes.csv')

# 코드 14-2

# In[ ]:


print(len(df))
display(df.head())

# 코드 14-3

# In[ ]:


import numpy as np

columns = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
for col in columns:
  df[col].replace(0, np.nan, inplace=True)

# 코드 14-4

# In[ ]:


df.dropna(inplace=True)
print(len(df))

# 코드 14-5

# In[ ]:


target = df.pop('Outcome')

# 코드 14-6

# In[ ]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(df, target, test_size=0.2,
                                                    random_state=0)
print(X_train.shape, y_train.shape)
print(X_test.shape, y_test.shape)

# 코드 14-7

# In[ ]:


from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 코드 14-8

# In[ ]:


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

model = Sequential()
model.add(Dense(12, activation='relu', input_dim=8))
model.add(Dense(8, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

# 코드 14-9

# In[ ]:


model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 코드 14-10

# In[ ]:


history = model.fit(X_train, y_train, epochs=30, batch_size=5,\
                    validation_data=(X_test, y_test))

# 코드 14-11

# In[ ]:


print(model.evaluate(X_train, y_train))
print(model.evaluate(X_test, y_test))

# 코드 14-12

# In[ ]:


import matplotlib.pyplot as plt

epochs = np.arange(1, len(history.history['loss']) + 1)

plt.figure(figsize=(5,3))
plt.plot(epochs, history.history['loss'], label='Training loss')
plt.plot(epochs, history.history['val_loss'], label='Validation loss')
plt.plot(epochs, history.history['accuracy'], label='Training acc')
plt.plot(epochs, history.history['val_accuracy'], label='Validation acc')
plt.xlabel('Epoch')
plt.legend()
plt.show()

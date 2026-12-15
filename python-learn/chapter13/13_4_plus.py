#!/usr/bin/env python
# coding: utf-8

# 1. 데이터 수집하기

# In[ ]:


from sklearn.datasets import fetch_openml
mnist = fetch_openml('mnist_784', as_frame=False, parser='auto')

# In[ ]:


print(mnist.keys())

# In[ ]:


print('데이터 크기:', mnist['data'].shape)
print('타깃 크기:', mnist['target'].shape)

# In[ ]:


import matplotlib.pyplot as plt

plt.figure(figsize=(2,2))
img = mnist['data'][0].reshape(28,28)
plt.imshow(img, cmap='binary')
plt.show()

# In[ ]:


print(mnist['target'][0])

# In[ ]:


plt.figure(figsize=(4,4))
for i in range(9):
plt.subplot(3,3,i+1)
plt.xticks([])
plt.yticks([])
plt.imshow(mnist['data'][i].reshape(28,28), cmap='binary')
plt.xlabel(mnist['target'][i])
plt.show()

# 2. 데이터 전처리하기

# In[ ]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(mnist['data'], mnist['target'],
                                   random_state=0)
print(X_train.shape, y_train.shape)
print(X_test.shape, y_test.shape)

# 3. 모델 생성하기

# In[ ]:


from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier()
knn.fit(X_train, y_train)

# 4. 모델 이용해 예측하기

# In[ ]:


y_pred = knn.predict(X_test)
print('테스트 세트 예측 값:\n', y_pred[:10])
print('테스트 세트 실제 타깃:\n', y_test[:10])

# 5. 모델 평가하기

# In[ ]:


print(f'훈련 세트 정확도: {knn.score(X_train, y_train):.3f}')
print(f'테스트 세트 정확도: {knn.score(X_test, y_test):.3f}')

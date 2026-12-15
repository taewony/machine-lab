#!/usr/bin/env python
# coding: utf-8

# 코드 13-1

# In[ ]:


from sklearn import datasets

iris = datasets.load_iris()

# 코드 13-2

# In[ ]:


print('iris 키:', iris.keys())

# 코드 13-3

# In[ ]:


print('데이터:\n', iris['data'][:5])

# 코드 13-4

# In[ ]:


print('특성 이름:', iris['feature_names'])

# 코드 13-5

# In[ ]:


print('타깃:\n', iris['target'][:5])

# 코드 13-6

# In[ ]:


print('타깃 이름:', iris['target_names'])

# 코드 13-7

# In[ ]:


print('데이터 크기:', iris['data'].shape)
print('타깃 크기:', iris['target'].shape)

# 코드 13-8

# In[ ]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(iris['data'], iris['target'],\2
                                                    random_state=0)
print(X_train.shape, y_train.shape)
print(X_test.shape, y_test.shape)

# 코드 13-9

# In[ ]:


from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier(n_neighbors=3)

# 코드 13-10

# In[ ]:


knn.fit(X_train, y_train)

# 코드 13-11

# In[ ]:


import numpy as np

X_new = np.array([[6, 3.5, 5, 1.5]])

# 코드 13-12

# In[ ]:


pred = knn.predict(X_new)
print(pred)

# 코드 13-13

# In[ ]:


print(iris['target_names'][pred])

# 코드 13-14

# In[ ]:


y_pred = knn.predict(X_test)
print('테스트 세트 예측 값:\n', y_pred)
print('테스트 세트 실제 타깃:\n', y_test)

# 코드 13-15

# In[ ]:


print(f'훈련 세트 정확도: {knn.score(X_train, y_train):.3f}')
print(f'테스트 세트 정확도: {knn.score(X_test, y_test):.3f}')

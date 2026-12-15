#!/usr/bin/env python
# coding: utf-8

# 코드 13-17

# In[ ]:


from sklearn import datasets
housing = datasets.fetch_california_housing()
print(housing.keys())

# 코드 13-18

# In[ ]:


print('데이터:\n', housing['data'][:3])

# 코드 13-19

# In[ ]:


print('특성 이름:', housing['feature_names'])

# 코드 13-20

# In[ ]:


print('타깃:\n', housing['target'][:5])
print('타깃 이름:', housing['target_names'])

# 코드 13-21

# In[ ]:


print('데이터 크기:', housing['data'].shape)
print('타깃 크기:', housing['target'].shape)

# 코드 13-22

# In[ ]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(housing['data'], housing['target'],
                                                    random_state=0)
print(X_train.shape, y_train.shape)
print(X_test.shape, y_test.shape)

# 코드 13-23

# In[ ]:


from sklearn.linear_model import LinearRegression

lr = LinearRegression()
lr.fit(X_train, y_train)

# 코드 13-24

# In[ ]:


import numpy as np

print('절편:', lr.intercept_)
print('계수:', np.round(lr.coef_,3))

# 코드 13-25

# In[ ]:


pred = lr.predict(X_test)
print('테스트 세트 예측 값 :\n', np.round(pred[:10],3))
print('테스트 세트 실제 타깃 :\n', y_test[:10])

# 코드 13-26

# In[ ]:


print(f'훈련 세트 정확도: {lr.score(X_train, y_train):.3f}')
print(f'테스트 세트 정확도: {lr.score(X_test, y_test):.3f}')

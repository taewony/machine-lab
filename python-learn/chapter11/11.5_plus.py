#!/usr/bin/env python
# coding: utf-8

# 1. 데이터 수집하기

# 2. CSV 파일 불러오기

# In[ ]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# In[ ]:


df = pd.read_csv('car20240731.csv')
print(len(df))
display(df.head())

# 3. 데이터 전처리하기

# In[ ]:


display(df.describe())

# In[ ]:


df = df[df['배기량']!=0]
print(len(df))
display(df.describe())

# 4. 시각화하기

# In[ ]:


df1 = df[df['연료']=='휘발유']
df2 = df[df['연료']=='경유']

# In[ ]:


plt.figure(figsize=(5,3))
plt.scatter(df1['배기량'], df1['CO2배출량(g_km)'], s=3, alpha=0.5, label='Gasoline')
plt.scatter(df2['배기량'], df2[' O2배출량(g_km)'], s=3, alpha=0.5, label='Diesel')
plt.legend()
plt.xlabel('displacement')
plt.ylabel('CO2 emissions')
plt.show()

# 5. 상관관계 분석하기

# In[ ]:


cor = df1['배기량'].corr(df1['CO2배출량(g_km)'])
print(cor)

cor = df2['배기량'].corr(df2['CO2배출량(g_km)'])
print(cor)

#!/usr/bin/env python
# coding: utf-8

# 코드 11-13

# In[ ]:


import pandas as pd

df = pd.DataFrame({'name': ['Jessica', 'Liam', 'Sophia', 'Ryan', 'Alex'],
                   'test': [45, 30, 40, 37, 48],
                   'assign1': [20, 17, 22, 18, 24],
                   'assign2': [19, 14, 18, 15, 25],
                   'sum': [84, 61, 80, 70, 97]})

df.rename(columns={'test':'exam'}, inplace=True)
display(df)

# 코드 11-14

# In[ ]:


sort_df = df.sort_values('sum', ascending=False)
display(sort_df)

# 코드 11-15

# In[ ]:


import numpy as np

df['grade'] = np.where(df['sum']>=90, 'A',
              np.where(df['sum']>=80, 'B', 'C'))
display(df)

# 코드 11-16

# In[ ]:


df['result'] = np.where(df['sum']>=80, 'pass', 'fail')
display(df)

# 코드 11-17

# In[ ]:


print(df['result'].value_counts())

# 코드 11-18

# In[ ]:


print(df['grade'].value_counts())

# 코드 11-19

# In[ ]:


df.drop(columns='result', inplace=True)
display(df)

# 코드 11-20

# In[ ]:


import matplotlib.pyplot as plt

plt.figure(figsize=(5,3))
plt.bar(df['name'], df['sum'])
plt.ylabel('score')
plt.show()

# 코드 11-21

# In[ ]:


# import matplotlib.pyplot as plt

plt.figure(figsize=(5,3))
plt.bar(df['name'], df['exam'], label='exam')
plt.bar(df['name'], df['assign1'], bottom=df['exam'], label='assign1')
plt.bar(df['name'], df['assign2'], bottom=df['exam']+df['assign1'], label='assign2')
plt.legend()
plt.ylabel('score')
plt.show()

# 코드 11-22

# In[ ]:


# import numpy as np
# import pandas as pd

df = pd.DataFrame({'name': ['Jessica', 'Liam', 'Sophia', 'Ryan', 'Alex'],
                   'gender': ['F', np.nan, np.nan, 'M', 'F'],
                   'score': [89, 75, 95, np.nan, 93]})
display(df)

# 코드 11-23

# In[ ]:


print(pd.isna(df))

# 코드 11-24

# In[ ]:


print(pd.isna(df))

# 코드 11-25

# In[ ]:


clean_df = df.dropna()
display(clean_df)

# 코드 11-26

# In[ ]:


clean_df = df.dropna(subset=['name','score'])
display(clean_df)

# 코드 11-27

# In[ ]:


df.dropna(subset=['name','score'], inplace=True)
display(df)

# 코드 11-28

# In[ ]:


# import pandas as pd

df = pd.DataFrame({'name': ['Jessica', 'Liam', 'Sophia', 'Ryan', 'Alex'],
                   'gender': ['F', np.nan, np.nan, 'M', 'F'],
                   'score': [89, 75, 95, np.nan, 93]})

df1 = df.fillna(0)
display(df1)

# 코드 11-29

# In[ ]:


df1 = df.fillna({'gender':'etc', 'score':0})
display(df1)

# 코드 11-30

# In[ ]:


df1 = df.fillna({'gender':'etc', 'score':0})
display(df1)

# 코드 11-31

# In[ ]:


df.fillna({'gender':'etc', 'score':df['score'].mean()}, inplace=True)
display(df)

# 코드 11-32

# In[ ]:


# import pandas as pd

df1 = pd.DataFrame({'name': ['Jessica', 'Liam', 'Sophia', 'Ryan',,'Alex'],
                    'gender': ['F', 'M', 'F', 'M', 'F'],
                    'age': [21, 23, 20, 22, 20]})

df2 = pd.DataFrame({'name': ['Sophia', 'Liam', 'Ryan', 'Alex', 'Jessica'],
                    'department': ['computer science', 'mathematics', 'law',
                    'computer science', 'law']})

# 코드 11-33

# In[ ]:


df3 = pd.merge(df1, df2)
display(df3)

# 코드 11-34

# In[ ]:


df3 = pd.merge(df1, df2, on='name')

# 코드 11-35

# In[ ]:


df4 = pd.DataFrame({'department': ['computer science', 'mathematics', 'law'],
                    'head of department': ['Steve', 'Emma', 'Carly']})

# 코드 11-36

# In[ ]:


df5 = pd.merge(df3, df4, on='department')
display(df5)

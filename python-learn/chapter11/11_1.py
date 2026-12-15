#!/usr/bin/env python
# coding: utf-8

# 코드 11-1

# In[ ]:


import pandas as pd

df = pd.DataFrame({'name': ['Jessica', 'Liam', 'Sophia', 'Ryan', 'Alex'],
                   'test': [45, 30, 40, 37, 48],
                   'assign1': [20, 17, 22, 18, 24],
                   'assign2': [19, 14, 18, 15, 25]})

# 코드 11-2

# In[ ]:


print(df)

# 코드 11-3

# In[ ]:


display(df)

# 코드 11-4

# In[ ]:


# import pandas as pd

df = pd.DataFrame([['Jessica',45,20,19],['Liam',30,17,14],['Sophia',40,22,18],
                   ['Ryan',37,18,15],['Alex',48,24,25]],
                   columns=['name','test','assign1','assign2'])

# 코드 11-5

# In[ ]:


# import pandas as pd

df = pd.DataFrame()
df['name'] = ['Jessica', 'Liam', 'Sophia', 'Ryan', 'Alex']
df['test'] = [45, 30, 40, 37, 48]
df['assign1'] = [20, 17, 22, 18, 24]
df['assign2'] = [19, 14, 18, 15, 25]

# 코드 11-6

# In[ ]:


# import pandas as pd

df = pd.DataFrame({'name': ['Jessica', 'Liam', 'Sophia', 'Ryan', 'Alex'],
                   'test': [45, 30, 40, 37, 48],
                   'assign1': [20, 17, 22, 18, 24],
                   'assign2': [19, 14, 18, 15, 25]})

print(df['name'])

# 코드 11-7

# In[ ]:


display(df[['name','test']])

# 코드 11-8

# In[ ]:


n = df.pop('name')

# 코드 11-9

# In[ ]:


for index, row in df.iterrows():
  print(index, row['name'], row['test'])

# 코드 11-10

# In[ ]:


df['sum'] = df['test']+df['assign1']+df['assign2']
display(df)

# 코드 11-11

# In[ ]:


display(df[df['sum']>=80])

# 코드 11-12

# In[ ]:


display(df[df['sum']>=80][['name','sum']])

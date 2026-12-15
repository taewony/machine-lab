#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import random

# In[ ]:


names = []
num = int(input('학생 수: '))

# In[ ]:


for i in range(num):
  names.append(input('학생 이름: '))
print(random.sample(names,2))

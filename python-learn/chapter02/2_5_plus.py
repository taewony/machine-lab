#!/usr/bin/env python
# coding: utf-8

# 1. 분 단위 시간을 시간과 분 단위로 변환하기

# In[ ]:


min = int(input('분 단위 시간: '))

# In[ ]:


hour = min // 60

# In[ ]:


min = min % 60

# In[ ]:


print(f'{hour}시간 {min}분')

# 2. 초 단위 시간을 시간, 분, 초 단위로 변환하기

# In[ ]:


second = int(input('초 단위 시간: '))

# In[ ]:


hour = second // (60*60)
second = second % (60*60)

# In[ ]:


min = second // 60
second = second % 60
print(f'{hour}시간 {min}분 {second}초')

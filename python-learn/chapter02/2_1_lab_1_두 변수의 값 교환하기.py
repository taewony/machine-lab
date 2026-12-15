#!/usr/bin/env python
# coding: utf-8

# 코드 2-6

# In[ ]:


a = 7
b = 11
temp = a
a = b
b = temp
print(a, b)

# 코드 2-7

# In[ ]:


a = 7
b = 11
a, b = b, a      # 위 코드의 03~05행을 한 문장으로 나타냄
print(a, b)

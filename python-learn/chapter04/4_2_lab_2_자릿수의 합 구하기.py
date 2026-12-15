#!/usr/bin/env python
# coding: utf-8

# 코드 4-17

# In[ ]:


num = int(input('정수: '))
sum = 0
while num>0:
  sum += num%10
  num = num//10
print(sum)

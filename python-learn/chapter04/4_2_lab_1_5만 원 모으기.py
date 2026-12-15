#!/usr/bin/env python
# coding: utf-8

# 코드 4-16

# In[ ]:


sum = 0
money = 100
day = 0
while sum<50000:
  sum += money
  day += 1
  money += 100
print(day)

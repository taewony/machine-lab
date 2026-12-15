#!/usr/bin/env python
# coding: utf-8

# 코드 3-14

# In[ ]:


year =int(input('연도: '))
if (year%400==0) or (year%4==0 and year%100!=0):
  print('윤년')
else:
  print('평년')

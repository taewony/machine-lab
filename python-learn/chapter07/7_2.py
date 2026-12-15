#!/usr/bin/env python
# coding: utf-8

# 코드 7-3

# In[ ]:


prices = {'아메리카노':2000,'라떼':3000,'녹차':2500}
a = prices.pop('라떼')
print(a)
print(prices)

# 코드 7-4

# In[ ]:


prices = {'아메리카노':2000,'라떼':3000,'녹차':2500}
del prices['라떼']
print(prices)

# 코드 7-5

# In[ ]:


prices = {'아메리카노':2000,'라떼':3000,'녹차':2500}
prices.clear()
print(prices)

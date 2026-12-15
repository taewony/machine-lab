#!/usr/bin/env python
# coding: utf-8

# In[ ]:


s = input('문자열: ')
for i in range(len(s)-1, -1, -1):
  print(s[i], end='')

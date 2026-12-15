#!/usr/bin/env python
# coding: utf-8

# 코드 2-31

# In[ ]:


cm = int(input('센티미터 단위 길이: '))
m = cm // 100
cm = cm % 100
print(f'{m}미터 {cm}센티미터')

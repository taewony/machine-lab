#!/usr/bin/env python
# coding: utf-8

# 코드 12-27

# In[ ]:


import math
import numpy as np

# In[ ]:


Tenv = float(input('주위 온도: '))
T0 = float(input('초기 온도: '))
t = int(input('지난 시간(분): '))
Tt = float(input(str(t)+'분 지난 뒤의 온도: '))

# In[ ]:


k = np.log((T0-Tenv)/(Tt-Tenv))/t
t = np.log((36.5-Tenv)/(T0-Tenv))/k

# In[ ]:


print(np.round(t,2), '분 전 사망')

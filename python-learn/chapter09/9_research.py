#!/usr/bin/env python
# coding: utf-8

# 코드 9-22

# In[ ]:


import numpy as np

# In[ ]:


n = int(input('표본 크기: '))
s_mean = float(input('표본 평균: '))
std = float(input('모집단 표준편차: '))

# In[ ]:


print(f'신뢰도 95% [{s_mean-1.96*std/np.sqrt(n)}, {s_mean+1.96*std/np.sqrt(n)}]')
print(f'신뢰도 99% [{s_mean-2.58*std/np.sqrt(n)}, {s_mean+2.58*std/np.sqrt(n)}]')

# 코드 9-23

# In[ ]:


# import numpy as np

# In[ ]:


n = int(input('표본 크기: '))
s_p = float(input('표본 비율: '))

# In[ ]:


print(f'신뢰도 95% [{s_p-1.96*np.sqrt(s_p*(1-s_p)/n)}, \
                    {s_p+1.96*np.sqrt(s_p*(1-s_p)/n)}]')
print(f'신뢰도 99% [{s_p-2.58*np.sqrt(s_p*(1-s_p)/n)}, \
                    {s_p+2.58*np.sqrt(s_p*(1-s_p)/n)}]')

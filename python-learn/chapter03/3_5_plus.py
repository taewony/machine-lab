#!/usr/bin/env python
# coding: utf-8

# 1. 섭씨 온도를 화씨 온도로 변환하기

# In[ ]:


celsius = int(input('섭씨 온도: '))

# In[ ]:


celsius*9/5+32

# 2. 화씨 온도를 섭씨 온도로 변환하기

# In[ ]:


fahrenheit = int(input('화씨 온도: '))

# In[ ]:


(fahrenheit-32)*5/9

# 3. 온도 변환기

# In[ ]:


kind = input('온도 종류(섭씨 또는 화씨): ')
temp = int(input(kind+' 온도: '))

# In[ ]:


if kind == '섭씨':
  print(f'화씨 온도 {temp*9/5+32}')
else:
  print(f'섭씨 온도 {(temp-32)*5/9}')

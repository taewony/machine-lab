#!/usr/bin/env python
# coding: utf-8

# 코드 3-4

# In[ ]:


import random
a = random.randint(1,100)
b = random.randint(1,100)
if a<b:
  a, b = b, a
print(a, b)

# 코드 3-5

# In[ ]:


height1 = int(input('키: '))
height2 = int(input('키: '))
if height1 > height2:
  print('키 차이:', height1-height2)
else:
  print('키 차이:', height2-height1)

# 코드 3-6

# In[ ]:


fee = 5000
age = int(input('나이: '))
if age < 8:
  print('입장료:', fee*0.7)
elif age < 60:
  print('입장료:', fee)
else:
  print('입장료:', fee*0.8)

#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import random

user = input('가위, 바위, 보: ')
com_rand = random.randint(1,3)
if com_rand == 1:
  computer = '가위'
elif com_rand == 2:
  computer = '바위'
else:
  computer = '보'
print(f'나:{user} 컴퓨터:{computer}')

if user == computer:
  print('무승부')
elif user=='가위' and computer=='보':
  print('승')
elif user=='바위' and computer=='가위':
  print('승')
elif user=='보' and computer=='바위':
  print('승')
else:
  print('패')

#!/usr/bin/env python
# coding: utf-8

# 코드 3-23

# In[ ]:


def div(x, y):
  return x//y, x%y

a = int(input('정수: '))
b = int(input('정수: '))
quotient, remainder = div(a, b)
print(f'{a}를 {b}로 나눈 몫은 {quotient}이고 나머지는 {remainder}')

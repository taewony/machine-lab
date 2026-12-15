#!/usr/bin/env python
# coding: utf-8

# 코드 3-16

# In[ ]:


import random

a = random.randint(1,100)
b = random.randint(1,100)
answer = int(input(f'{a}+{b}= '))
if answer==a+b:
  print('맞혔습니다.')
else:
  print('틀렸습니다.')

a = random.randint(1,100)
b = random.randint(1,100)
answer = int(input(f'{a}+{b}= '))
if answer==a+b:
  print('맞혔습니다.')
else:
  print('틀렸습니다.')

# 코드 3-17

# In[ ]:


# import random

def rand_add():
  a = random.randint(1,100)
  b = random.randint(1,100)
  answer = int(input(f'{a}+{b}= '))
  if answer==a+b:
    print('맞혔습니다.')
  else:
    print('틀렸습니다.')

rand_add()
rand_add()

# 코드 3-18

# In[ ]:


def func():
  print('함수입니다.')

print('함수 호출 전입니다.')
func()
print('함수 호출 후입니다.')

# 코드 3-19

# In[ ]:


def add(x, y):
  print(x+y)

a = int(input('정수: '))
b = int(input('정수: '))
add(a, b)

# 코드 3-20

# In[ ]:


def add(x, y):
  return x+y

a = int(input('정수: '))
b = int(input('정수: '))
print(add(a, b))

# 코드 3-21

# In[ ]:


import random

def bigsmall(x, y):
  if x>y:
    return x, y
  else:
    return y, x

a = random.randint(1, 100)
b = random.randint(1, 100)
a, b = bigsmall(a, b)
print(a, b)

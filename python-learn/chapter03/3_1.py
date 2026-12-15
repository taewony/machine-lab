#!/usr/bin/env python
# coding: utf-8

# 코드 3-1

# In[ ]:


a, b, c = 10, 20, 20
print(f'{a}=={b}: {a==b}')
print(f'{a}!={b}: {a!=b}')
print(f'{a}>{b}: {a>b}')
print(f'{b}<{c}: {b<c}')
print(f'{a}>={b}: {a>=b}')
print(f'{b}<={c}: {c<=c}')

# 코드 3-2

# In[ ]:


import random

a = random.randint(1,5)
answer = int(input('선택한 수를 맞혀보세요(1~5): '))
print(a == answer, '선택한 수는', a)

# 코드 3-3

# In[ ]:


# import random

a = random.randint(10,50)
b = random.randint(2,9)
my_quotient = int(input(f'{a}를 {b}로 나눈 몫: '))
print(a//b == my_quotient)
my_remainder = int(input(f'{a}를 {b}로 나눈 나머지: '))
print(a %b == my_remainder)

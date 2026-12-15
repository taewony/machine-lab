#!/usr/bin/env python
# coding: utf-8

# 코드 4-1

# In[ ]:


import random

print(random.randint(1,100))
print(random.randint(1,100))
print(random.randint(1,100))
print(random.randint(1,100))
print(random.randint(1,100))

# 코드 4-2

# In[ ]:


import random

for i in range(5):
  print(random.randint(1,100))

# 코드 4-3

# In[ ]:


for a in range(3):
  print('안녕')

# 코드 4-4

# In[ ]:


for a in range(2, 5):
  print(a)

# 코드 4-5

# In[ ]:


for a in range(10, 1, -3):
  print(a)

# 코드 4-6

# In[ ]:


sum = 1+2+3+4+5
print(sum)

# 코드 4-7

# In[ ]:


sum = 0
sum += 1
sum += 2
sum += 3
sum += 4
sum += 5
print(sum)

# 코드 4-8

# In[ ]:


sum = 0
for a in range(1, 6):
  sum += a
print(sum)

# 코드 4-9

# In[ ]:


num = int(input('정수: '))
for a in range(1, num+1):
  if num%a == 0:
    print(a, end=' ')

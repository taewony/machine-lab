#!/usr/bin/env python
# coding: utf-8

# 코드 5-1

# In[ ]:


cubes = []
for x in range(1, 11):
  cubes.append(x**3)
print(cubes)

# 코드 5-2

# In[ ]:


sequence = []
for x in range(1, 101):
  if x%7 == 0:
    sequence.append(x)
print(sequence)

# 코드 5-3

# In[ ]:


score = [71, 80, 60, 90, 65]
result = []

for a in score:
  if a >= 70:
    result.append('합격')
  else:
    result.append('불합격')
print(result)

# 코드 5-4

# In[ ]:


score = [71, 80, 60, 90, 65]
result = ['합격' if a>=70 else '불합격' for a in score]
print(result)

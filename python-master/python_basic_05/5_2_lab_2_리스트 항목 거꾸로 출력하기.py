#!/usr/bin/env python
# coding: utf-8

# In[ ]:


pl = ['python', 'C', 'java']

print("#1")
for i in range(len(pl)-1, -1, -1):
  print(pl[i])

print("#2")
pl.reverse()
print(pl)

print("#3")
[print(lang) for lang in pl[::-1]]

print("#4")
[print(lang) for lang in reversed(pl)]


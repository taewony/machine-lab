#!/usr/bin/env python
# coding: utf-8

# In[ ]:


lst = []
i = 1

# In[ ]:


while True:
  s = input(f'{i}번 학생 좋아하는 친구(,로 구분) 또는 exit: ')
  if s=='exit':
    break
  lst.extend(s.split(','))
  i += 1

# In[ ]:


print(lst)

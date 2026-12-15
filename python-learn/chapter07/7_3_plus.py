#!/usr/bin/env python
# coding: utf-8

# 1. 선호하는 프로그래밍 언어 조사

# In[ ]:


langs = {'Python':0,'C':0,'Java':0,'JavaScript':0}

# In[ ]:


while True:
  s = input('선호하는 언어(Python,C,Java,JavaScript) 또는 종료: ')
  if s=='종료':
    print('종료합니다.')
    break
  elif s in langs:
    langs[s] += 1
  else:
    print(f'{s}는 등록되지 않은 언어입니다.')

# In[ ]:


for key, value in langs.items():
  print(key, value)

# 2. 사용 가능한 프로그래밍 언어 조사

# In[ ]:


langs = {}

# In[ ]:


while True:
  s = input('사용 가능한 언어(,로 구분) 또는 종료: ')
  s = s.lower()
  if s=='종료':
    print('종료합니다.')
    break
  for a in s.split(','):
    if a in langs:
      langs[a] += 1
    else:
      langs[a] = 1

# In[ ]:


for key, value in langs.items():
  print(key, value)

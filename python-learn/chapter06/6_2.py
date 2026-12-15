#!/usr/bin/env python
# coding: utf-8

# 코드 6-3

# In[ ]:


lower_list = []

while True:
  s = input('영어 단어 또는 exit: ')
  if s == 'exit':
    break
  lower_list.append(s.lower())
for a in lower_list:
  print(a)

# 코드 6-4

# In[ ]:


s = input('문자열: ')
if s.find('희망') != -1:
  print('포함')
else:
  print('포함 안됨')

# 코드 6-5

# In[ ]:


s = input('몸무게: ')
if s.find('kg')!=-1:
  s = s.rstrip('kg')
print(s)

# 코드 6-6

# In[ ]:


a = '수학, 정보'
b = '정보, 과학'
lst = a.split(', ')
lst.extend(b.split(', '))
print(lst)

# 코드 6-7

# In[ ]:


while True:
  id = input('아이디: ')
  if len(id)<5:
    print('길이가 짧습니다.')
  elif id.isalnum()!=True:
    print('아이디는 알파벳과 숫자로 이루어져야 합니다.')
  else:
    break
print(f'아이디는 {id}입니다.')

# 코드 6-8

# In[ ]:


s = input('키: ')
if s.find('cm')!=-1:
  height = float(s.rstrip('cm'))
else:
  height = float(s)
print(height)

# 코드 6-9

# In[ ]:


c1 = input('알파벳 소문자: ')
c2 = input('알파벳 소문자: ')

if c1 > c2:
  diff = ord(c1)-ord(c2)
else:
  diff = ord(c2)-ord(c1)
print('떨어진 정도:', diff)

#!/usr/bin/env python
# coding: utf-8

# 1. 동물 이름 퀴즈

# In[ ]:


words = {'사자':'lion','호랑이':'tiger','토끼':'rabbit'}

# In[ ]:


for key, value in words.items():
  ans = input(key+' 영어 이름은? ')
  if ans == value:
    print('맞았습니다.')
  else:
    print('틀렸습니다.')

# 2. 영어 단어 퀴즈

# In[ ]:


!pip install googletrans==4.0.0-rc1

# In[ ]:


import googletrans
translator = googletrans.Translator()

# In[ ]:


words = {}

# In[ ]:


def registration():
  s = input('등록할 단어: ')
  if s in words:
    print('등록된 단어입니다.')
  else:
    words[s] = translator.translate(s, dest='en').text

# In[ ]:


def quiz():
  for key, value in words.items():
    ans = input(key+' 영어 이름은? ')
    if ans == value:
      print('맞았습니다.')
    else:
      print('틀렸습니다.')

# In[ ]:


while True:
  sel = int(input('1.등록 2.퀴즈 3.종료: '))
  if sel==3:
    print('종료합니다.')
    break
  elif sel==1:
    registration()
  elif sel==2:
    quiz()
  else:
    print('잘못 입력했습니다.')

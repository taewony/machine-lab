#!/usr/bin/env python
# coding: utf-8

# 1. 영어와 일어로 번역하기

# In[ ]:


!pip install googletrans==4.0.0-rc1

# In[ ]:


import googletrans
translator = googletrans.Translator()

# In[ ]:


# print(googletrans.LANGUAGES)

# In[ ]:


src = input('번역할 내용을 입력하세요: ')
dest = translator.translate(src, dest='en')
print(f'영어: {dest.text}')
dest = translator.translate(src, dest='ja')
print(f'일본어: {dest.text}')

# 2. 번역기

# In[ ]:


# !pip install googletrans==4.0.0-rc1

# In[ ]:


import googletrans
translator = googletrans.Translator()

# In[ ]:


while True:
  lang = input('도착어 선택(영어, 일본어, 독일어, 종료): ')
  if lang=='종료':
    print('종료합니다.')
    break
  elif lang=='영어':
    lang = 'en'
  elif lang=='일본어':
    lang = 'ja'
  elif lang=='독일어':
    lang = 'de'
  else:
    print('잘못 입력했습니다.')
    continue
  src = input('번역할 내용을 입력하세요: ')
  dest = translator.translate(src, dest=lang)
  print(dest.text)

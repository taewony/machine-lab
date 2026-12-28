#!/usr/bin/env python
# coding: utf-8

# 1. 문장을 모스 부호로 변환하기

alphabet = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
morse = ['.-','-...','-.-.','-..','.','..-.','--.',
         '....','..','.---','-.-','.-..','--','-.',
         '---','.--.','--.-','.-.','...','-','..-',
         '...-','.--','-..-','-.--','--..']

# In[ ]:


s = input('알파벳 문자열: ')

for i in range(len(s)):
  if s[i] in alphabet:
    print(morse[alphabet.index(s[i])], end=' ')

# 2. 모스 부호를 문장으로 변환하기
# L (인덱스 11): .-..
# O (인덱스 14): ---
# V (인덱스 21): ...-
# E (인덱스 4): .
# U (인덱스 20): ..-
m = '.-.. --- ...- . ..-'
# m = input('모스 부호열(공백으로 구분): ')
m = m.split(' ')

# In[ ]:


for i in range(len(m)):
  if m[i] in morse:
    print(alphabet[morse.index(m[i])], end='')
  else:
    print('모스 부호가 아닙니다.')

#!/usr/bin/env python
# coding: utf-8

# 1. 조선 왕조 계보 순서대로 출력하기

# In[ ]:


dynasties = ['태조','정종','태종','세종','문종','단종','세조','예종','성종',
             '연산군','중종','인종','명종','선조','광해군','인조','효종',
             '현종','숙종','경종','영조','정조','순조','헌종','철종', '고종', '순종']

# In[ ]:


for i in range(len(dynasties)):
  print(f'{i+1}대: {dynasties[i]}')

# 2. 조선 왕 계보 사전

# In[ ]:


dynasties = ['태조','정종','태종','세종','문종','단종','세조','예종','성종',
             '연산군','중종','인종','명종','선조','광해군','인조','효종',
             '현종','숙종','경종','영조','정조','순조','헌종','철종', '고종', '순종']

# In[ ]:


answer = input('순번 또는 왕 이름: ')

# In[ ]:


if answer.isdigit():
  num = int(answer)
  if num>=1 and num<=27:
    print(dynasties[num-1])
  else:
    print('1~27대까지 있습니다.')
else:
  if answer in dynasties:
    print(dynasties.index(answer)+1, '대 왕입니다.')
  else:
    print(answer, '이름을 가진 왕은 없습니다.')

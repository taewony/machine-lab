#!/usr/bin/env python
# coding: utf-8

# 코드 4-13

# In[ ]:


a = 1
while a<=3:
  print(f'{a}회 반복')
  a += 1

# 코드 4-14

# In[ ]:


sum = 0
a = 1
while a<=5:
  sum += a
  a += 1
print(sum)

# 코드 4-15

# In[ ]:


while True:
  answer = input('이름 or 나이 or 종료: ')
  if answer == '종료':
    print('종료하겠습니다.')
    break
  elif answer.isdigit():
    print(f'{answer}세이군요')
  else:
    print(f'{answer}님! 반갑습니다.')

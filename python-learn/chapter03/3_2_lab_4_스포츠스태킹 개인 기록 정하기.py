#!/usr/bin/env python
# coding: utf-8

# 코드 3-10

# In[ ]:


try1 = int(input('첫 번째 기록(초): '))
try2 = int(input('두 번째 기록(초): '))
try3 = int(input('세 번째 기록(초): '))

if try1 < try2:
  if try1 < try3:
    print('선수 기록:', try1)
  else:
    print('선수 기록:', try3)
else:
  if try2 < try3:
    print('선수 기록:', try2)
  else:
    print('선수 기록:', try3)

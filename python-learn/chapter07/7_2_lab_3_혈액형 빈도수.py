#!/usr/bin/env python
# coding: utf-8

# In[ ]:


blood = {'A':0,'B':0,'O':0,'AB':0}

# In[ ]:


while True:
  s = input('혈액형(A, B, O, AB) 또는 종료: ')
  if s=='종료':
    print('종료합니다.')
    break
  elif s in blood:
    blood[s] += 1
  else:
    print('잘못 입력했습니다.')

# In[ ]:


for key, value in blood.items():
  print(key, value)

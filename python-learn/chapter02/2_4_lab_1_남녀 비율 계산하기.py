#!/usr/bin/env python
# coding: utf-8

# 코드 2-30

# In[ ]:


male_num = int(input('남성 지원자 수: '))
female_num = int(input('여성 지원자 수: '))
total = male_num + female_num
print(f'남성 비율: {male_num/total:.2f} 여성 비율: {female_num/total:.2f}')

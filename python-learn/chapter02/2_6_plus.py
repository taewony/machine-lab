#!/usr/bin/env python
# coding: utf-8

# 1. 주문 금액 계산기 I

# In[ ]:


americano = int(input('아메리카노 주문 수: '))
latte = int(input('라떼 주문 수: '))
greentea = int(input('녹차 주문 수: '))

# In[ ]:


sum = americano*2000 + latte*3000 + greentea*2500

# In[ ]:


print('주문 금액:', sum)

# 2. 주문 금액 계산기 II

# In[ ]:


americano_price = 2000
latte_price = 3000
greentea_price = 2500

# In[ ]:


sum = 0

# In[ ]:


americano_num = int(input('아메리카노 주문 수: '))
sum += americano_num * americano_price

# In[ ]:


latte_num = int(input('라떼 주문 수: '))
sum += latte_num * latte_price

greentea_num = int(input('녹차 주문 수: '))
sum += greentea_num * greentea_price

# In[ ]:


print('주문 금액:', sum)

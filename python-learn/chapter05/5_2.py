#!/usr/bin/env python
# coding: utf-8

# 코드 5-5

# In[ ]:


menus = ['자장면', '짬뽕', '볶음밥']
for i in range(3):
  print(menus[i])

# 코드 5-6

# In[ ]:


menus = ['자장면', '짬뽕', '볶음밥']
for i in range(len(menus)):
  print(menus[i])

# 코드 5-7

# In[ ]:


menus = ['자장면', '짬뽕', '볶음밥']
for a in menus:
  print(a)

# 코드 5-8

# In[ ]:


menus = ['자장면', '짬뽕', '볶음밥']
for i, a in enumerate(menus):
  print(i, a)

# 코드 5-9

# In[ ]:


pl = []
pl.append('파이썬')
pl.append('C')
print(pl)

# 코드 5-10

# In[ ]:


pl = ['파이썬', '자바']
pl.insert(1, 'C')
print(pl)

# 코드 5-11

# In[ ]:


pl = ['파이썬', 'C']
pl.extend(['C++', '자바'])
print(pl)

# 코드 5-12

# In[ ]:


pets = ['dog', 'cat', 'hamster', 'hedgehog', 'parrot', 'lizard']
select1 = pets.pop(3)
print(select1)
select2 = pets.pop()
print(select2)
print(pets)

# 코드 5-13

# In[ ]:


pets = ['dog', 'cat', 'hamster', 'hedgehog', 'parrot', 'lizard']
del pets[3], pets[-1]
print(pets)

# 코드 5-14

# In[ ]:


pets = ['dog', 'cat', 'hamster', 'hedgehog', 'parrot', 'lizard']
pets.remove('hedgehog')
print(pets)

# 코드 5-15

# In[ ]:


pets = ['dog', 'cat', 'hamster', 'hedgehog', 'parrot', 'lizard']
pets.clear()
print(pets)

# 코드 5-16

# In[ ]:


nations = ['한국', '미국', '영국', '일본']
nations.reverse()
print(nations)

# 코드 5-17

# In[ ]:


nations = ['한국', '미국', '영국', '일본']
nations.sort()
print(nations)
nations.sort(reverse=True)
print(nations)

# 코드 5-18

# In[ ]:


months = ['January','February','March','April','May','June',
          'July','August','September','October','November','December']
answer = input('월(영어): ')

if answer in months:
  print(months.index(answer)+1)
else:
  print('잘못 입력했습니다.')

# 코드 5-19

# In[ ]:


import random

colors = ['ivory', 'lavender', 'lightcyan', 'lightyellow', 'palegreem']
print(random.choice(colors))
print(random.sample(colors,3))
print(random.choices(colors,k=3))

# 코드 5-20

# In[ ]:


# import random

colors = ['ivory', 'lavender', 'lightcyan', 'lightyellow', 'palegreem']
random.shuffle(colors)
print(colors[:3])

# 코드 5-21

# In[ ]:


scores = [85, 95, 70, 75, 99, 93, 88]

print('최댓값:', max(scores))
print('최솟값:', min(scores))
print('합:', sum(scores))
print('평균:', sum(scores)/len(scores))

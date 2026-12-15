#!/usr/bin/env python
# coding: utf-8

# 코드 8-14

# In[ ]:


import matplotlib.pyplot as plt

cat = plt.imread('cat1.jpg')
plt.imshow(cat)
plt.show()

# 코드 8-15

# In[ ]:


# import matplotlib.pyplot as plt

cat = plt.imread('cat1.jpg')

plt.figure(figsize=(3,3))
plt.imshow(cat)
plt.axis('off')
plt.savefig('result.png')
plt.show()

# 코드 8-16

# In[ ]:


# import matplotlib.pyplot as plt

cat = plt.imread('cat1.jpg')
dog = plt.imread('dog1.jpg')

plt.figure(figsize=(5,3))

plt.subplot(1, 2, 1)
plt.imshow(cat)
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(dog)
plt.axis('off')

plt.show()

# 코드 8-17

# In[ ]:


# import matplotlib.pyplot as plt

cat = plt.imread('cat1.jpg')
dog = plt.imread('dog1.jpg')
imgs = [cat, dog]

plt.figure(figsize=(5,3))
for i in range(len(imgs)):
  plt.subplot(1, 2, i+1)
  plt.imshow(imgs[i])
  plt.axis('off')
plt.show()

# 코드 8-18

# In[ ]:


# import matplotlib.pyplot as plt

cat = plt.imread('cat1.jpg')
dog = plt.imread('dog1.jpg')
imgs = [cat, dog]
labels = ['cat', 'dog']

plt.figure(figsize=(5,3))
for i in range(len(imgs)):
  plt.subplot(1, 2, i+1)
  plt.imshow(imgs[i])
  plt.xticks([])
  plt.yticks([])
  plt.xlabel(labels[i])
plt.show()

# 코드 8-19

# In[ ]:


# import matplotlib.pyplot as plt
import os

imgs = os.listdir('dog')

plt.figure(figsize=(5,5))
for i in range(len(imgs)):
  plt.subplot(2,2,i+1)
  img = plt.imread(os.path.join('dog', imgs[i]))
  plt.imshow(img)
  plt.axis('off')
plt.show()

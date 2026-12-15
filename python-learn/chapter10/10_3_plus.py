#!/usr/bin/env python
# coding: utf-8

# 1. 자동차 클래스 생성

# In[ ]:


class Car:
  def __init__(self, model, fuelefficiency):
    self.__model = model
    self.__fuelefficiency = fuelefficiency

  def get_model(self):
    return self.__model

  def get_fuelefficiency(self):
    return self.__fuelefficiency

  def set_fuelefficiency(self, fuelefficiency):
    self.__fuelefficiency = fuelefficiency

  def get_fuelamount(self, distance):
    return distance/self.__fuelefficiency

# 2. 자동차 객체 생성

# In[ ]:


car1 = Car('GV70', 12)

# 3. 메서드 활용

# In[ ]:


print('모델명:', car1.get_model())
print('연비:', car1.get_fuelefficiency())
distance = float(input('주행 거리(km): '))
print('연료량:', car1.get_fuelamount(distance))

#!/usr/bin/env python
# coding: utf-8

# CODE 2-6

a = 7
b = 11
temp = a
a = b
b = temp
print(a, b)

# CODE 2-7

a = 7
b = 11
a, b = b, a      # 위 CODE의 03~05행을 한 문장으로 나타냄
print(a, b)

#!/usr/bin/env python
# coding: utf-8

# CODE 5-1
# list append


cubes = []
for x in range(1, 11):
  cubes.append(x**3)
print(cubes)

# CODE 5-2
# selective list append

sequence = []
for x in range(1, 101):
  if x%7 == 0:
    sequence.append(x)
print(sequence)

# CODE 5-3
# In: score, Out: result (For Loop)

score = [71, 80, 60, 90, 65]
result = []

for a in score:
  if a >= 70:
    result.append('합격')
  else:
    result.append('불합격')
print(result)

# CODE 5-4
# list comprehension

score = [71, 80, 60, 90, 65]
result = ['합격' if a>=70 else '불합격' for a in score]
print(result)

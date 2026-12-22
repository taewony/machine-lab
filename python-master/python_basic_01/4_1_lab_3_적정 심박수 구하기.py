#!/usr/bin/env python
# coding: utf-8

# CODE 4-12

# 나이와 안정 시 심박수를 사용자로부터 입력받는다
age = int(input('나이: '))
resting_HR = int(input('안정 시 심박수: '))

# 운동 강도를 40%부터 80%까지 10%씩 증가시키며 반복
for a in range(40, 80+1, 10):
    # 강도(a%)를 소수(0.4 ~ 0.8)로 변환
    intensity = a / 100

    # 카르보넨 공식으로 목표 심박수 계산
    # 목표심박수 = 안정시심박수 + (최대심박수 - 안정시심박수) × 운동강도
    # 여기서 최대심박수는 (220 - 나이)로 추정
    target_HR = (((220 - age) - resting_HR) * intensity) + resting_HR

    # 계산된 강도와 목표 심박수를 출력
    print(f'강도:{a}% 목표 심박수:{target_HR}bpm')

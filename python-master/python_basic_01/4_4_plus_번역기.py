#!/usr/bin/env python
# coding: utf-8

# ============================================================
# 0. 라이브러리 설치 (최초 1회, Jupyter 셸 명령)
# ============================================================
# !pip install googletrans==4.0.2

# ============================================================
# 1. 고정 언어 번역 예제 (영어 / 일본어)
# ============================================================
import asyncio
from googletrans import Translator   # Google 번역 라이브러리 import

async def main():
    # 1. 지원 언어 딕셔너리 정의 (추후 언어 추가/삭제가 쉬움)
    languages = {
        '영어': 'en',
        '일본어': 'ja',
        '독일어': 'de',
        '한국어': 'ko',
        '중국어': 'zh-cn'  # 번체는 'zh-tw'
    }

    async with Translator() as translator:
        # ============================================================
        # 1. 고정 언어 번역 예제 (영어)
        # ============================================================
        src = input('번역할 내용을 입력하세요: ')
        dest_en = await translator.translate(src, dest='en')
        print(f'영어: {dest_en.text}\n')

        # ============================================================
        # 2. 대화형 번역기 (도착어 선택 → 번역 → 반복)
        # ============================================================
        # 안내 문구에 딕셔너리의 키 목록을 자동으로 표시
        lang_menu = ', '.join(languages.keys())

        while True:
            lang = input(f'도착어 선택({lang_menu}, 종료): ').strip()
            
            if lang == '종료':
                print('종료합니다.')
                break
            elif lang in languages:
                lang_code = languages[lang]
            else:
                print('잘못 입력했습니다. 목록에 있는 언어를 입력해 주세요.\n')
                continue

            src = input('번역할 내용을 입력하세요: ')
            result = await translator.translate(src, dest=lang_code)
            print(f'[{lang} 번역 결과]: {result.text}\n')

if __name__ == '__main__':
    asyncio.run(main())

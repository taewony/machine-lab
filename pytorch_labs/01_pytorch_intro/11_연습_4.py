"""
학생 실습 파일
원본 노트북 셀: 12
실습 단위: 연습 4

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#연습 4
import torch

if torch.cuda.is_available():
    print('GPU가 사용 가능합니다.')
    print(f'사용 가능한 GPU 개수: {torch.cuda.device_count()}')
    print(f'현재 GPU 이름: {torch.cuda.get_device_name(0)}')
else:
    print('GPU를 사용할 수 없습니다. CPU 모드로 실행됩니다.')

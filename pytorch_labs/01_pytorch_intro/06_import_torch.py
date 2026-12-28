"""
학생 실습 파일
원본 노트북 셀: 6
실습 단위: import torch

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
import torch

def test_installation():
    print('PyTorch Version:{torch.__version__}')
    if torch.cuda.is_available():
        print('CUDA is available. GPU를 사용합니다.')
        print(f'사용 가능한 GPU 개수: {torch.cuda.device_count()}')
        print(f'현재 GPU 이름: {torch.cuda.get_device_name(0)}')
    else:
        print('CUDA를 사용할 수 없습니다. CPU 모드로 실행합니다.')

test_installation()

"""
학생 실습 파일
원본 노트북 셀: 34
실습 단위: GPU 사용 여부 확인

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
import torch

# GPU 사용 여부 확인
if torch.cuda.is_available():
    # GPU에서 텐서 생성 (device='cuda')
    gpu_tensor = torch.tensor([1, 2, 3], device='cuda')
    # GPU 텐서를 CPU로 이동 후 NumPy 배열로 변환
    np_from_gpu = gpu_tensor.cpu().numpy()
    print(f'GPU 텐서 -> NumPy 배열: {np_from_gpu}')
else:
    print('CUDA를 사용할 수 없습니다. GPU가 지원되지 않는 환경입니다.')

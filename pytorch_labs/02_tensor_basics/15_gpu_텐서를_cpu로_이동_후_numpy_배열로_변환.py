"""
학생 실습 파일
원본 노트북 셀: 33
실습 단위: GPU 텐서를 CPU로 이동 후 NumPy 배열로 변환

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
if torch.cuda.is_available():
    gpu_tensor = torch.tensor([1, 2, 3], device='cuda')
    # GPU 텐서를 CPU로 이동 후 NumPy 배열로 변환
    np_from_gpu = gpu_tensor.cpu().numpy()
    print(f'GPU 텐서 -> NumPy 배열: {np_from_gpu}')

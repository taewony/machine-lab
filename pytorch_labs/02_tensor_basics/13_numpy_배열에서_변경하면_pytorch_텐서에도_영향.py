"""
학생 실습 파일
원본 노트북 셀: 31
실습 단위: NumPy 배열에서 변경하면 PyTorch 텐서에도 영향

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
# NumPy 배열에서 변경하면 PyTorch 텐서에도 영향
np_arr[0] = 100
print(f'변경 후 tensor_from_np: {tensor_from_np}')  # 첫 원소가 100으로 바뀜

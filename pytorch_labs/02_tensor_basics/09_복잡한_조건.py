"""
학생 실습 파일
원본 노트북 셀: 27
실습 단위: 복잡한 조건

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#복잡한 조건
mask_complex = (data > 30) & (data < 80)
print(f'복합 조건 마스크:\n {mask_complex}')

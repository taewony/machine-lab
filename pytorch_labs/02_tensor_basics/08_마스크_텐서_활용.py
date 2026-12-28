"""
학생 실습 파일
원본 노트북 셀: 26
실습 단위: 마스크 텐서 활용

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
#마스크 텐서 활용
#원소 추출
selected_data = data[mask]
print(f'50보다 큰 값들: {selected_data}')

#원소 수정
# 조건에 맞는 원소를 -1로 수정
data[mask] = -1
print(f'수정된 텐서:\n {data}')

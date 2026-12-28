"""
학생 실습 파일
원본 노트북 셀: 37
실습 단위: GPU에서 생성된 텐서 x를 CPU로 이동

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
# GPU에서 생성된 텐서 x를 CPU로 이동
x_cpu = x.cpu()
print(f'x_cpu가 위치한 디바이스: {x_cpu.device}')

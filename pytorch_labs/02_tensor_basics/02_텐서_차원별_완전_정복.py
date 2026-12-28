"""
학생 실습 파일
원본 노트북 셀: 20
실습 단위: 텐서 차원별 완전 정복

실행 전: 해당 장의 README.md와 루트 README.md를 확인하세요.
"""
# 텐서 차원별 완전 정복

def explore_tensor_dimensions():
    #차원별 텐서의 실제 의미와 활용법
    print("텐서 차원별 탐험을 시작합니다!")
    print("=" * 50)

    # 0차원: 스칼라 (딥러닝에서 손실값 등)
    loss_value = torch.tensor(0.245)
    print(f"0차원 (스칼라): {loss_value}")
    print(f"   실제 의미: 모델의 손실값")
    print(f"   모양: {loss_value.shape}")
    print(f"   차원 수: {loss_value.dim()}\n")

    # 1차원: 벡터 (단어 임베딩, 특성 벡터 등)
    word_embedding = torch.tensor([0.2, -0.1, 0.8, 0.5])
    print(f"1차원 (벡터): {word_embedding}")
    print(f"   실제 의미: '사랑'이라는 단어의 4차원 임베딩")
    print(f"   모양: {word_embedding.shape}")
    print(f"   차원 수: {word_embedding.dim()}\n")

    # 2차원: 행렬 (이미지, 가중치 행렬 등)
    grayscale_image = torch.randint(0, 256, (4, 4))
    print(f"2차원 (행렬):\n{grayscale_image}")
    print(f"   실제 의미: 4×4 픽셀 흑백 이미지")
    print(f"   모양: {grayscale_image.shape}")
    print(f"   차원 수: {grayscale_image.dim()}\n")

    # 3차원: 컬러 이미지 (높이×너비×채널)
    color_image = torch.randint(0, 256, (3, 4, 4))  # RGB 각 채널
    print(f"3차원 (컬러 이미지): 모양 {color_image.shape}")
    print(f"   실제 의미: 4×4 픽셀 컬러 이미지 (RGB)")
    print(f"   해석: 3개 채널 × 4높이 × 4너비")
    print(f"   차원 수: {color_image.dim()}\n")

    # 4차원: 배치 이미지 (배치×채널×높이×너비)
    batch_images = torch.randint(0, 256, (2, 3, 4, 4))
    print(f"4차원 (이미지 배치): 모양 {batch_images.shape}")
    print(f"   실제 의미: 2장의 4×4 컬러 이미지 묶음")
    print(f"   해석: 2배치 × 3채널 × 4높이 × 4너비")
    print(f"   차원 수: {batch_images.dim()}\n")

    print("딥러닝에서 각 차원의 의미:")
    print("   • 배치 차원: 한 번에 처리할 데이터 개수")
    print("   • 특성 차원: 데이터의 특징 개수")
    print("   • 시퀀스 차원: 시계열 데이터의 길이")
    print("   • 공간 차원: 이미지의 높이, 너비")

# 실행
explore_tensor_dimensions()

# Why VRAM Size Matters for Matrix Multiplication and AI Inference

**VRAM size determines whether model weights, intermediate activations, and the KV cache can stay directly inside fast GPU memory without falling back to slow system RAM or disk.**

Because AI inference is essentially a massive sequence of matrix multiplications, running out of VRAM forces data transfers over the PCIe bus, which creates a severe speed bottleneck or crashes the program entirely with an Out-Of-Memory (OOM) error.

---

## 1. Where VRAM Goes During AI Inference

During inference, VRAM is divided into three main buckets:

* **Model Weights:** Static parameters (matrices) loaded into memory before inference begins. For example, a 7B parameter model in FP16 (2 bytes per parameter) requires ~14 GB of VRAM just to sit idle.
* **KV Cache (Key-Value Cache):** In transformer models, past token computations are stored in VRAM so the GPU does not have to recalculate them for every new token. As context length or batch size grows, the KV cache scales linearly and consumes massive amounts of VRAM.
* **Intermediate Activations & Workspaces:** Temporary matrices generated during forward passes (e.g., matrix multiplication buffers for libraries like cuBLAS or FlashAttention) require scratchpad space in VRAM.

---

## 2. Why Matrix Multiplication Needs Large, Local VRAM

| Factor | Impact on Matrix Multiplication & Inference |
| :--- | :--- |
| **Memory Bandwidth vs. Compute** | Modern GPUs compute matrix math (via Tensor Cores) much faster than they can read data from memory. Inference is typically **memory-bandwidth bound**, meaning speed depends on how fast matrices move from VRAM to the compute units. |
| **The PCIe Bottleneck** | High-speed VRAM (e.g., GDDR6X, HBM3) moves data at **500 GB/s to 3+ TB/s**. If matrices spill over into system RAM, they must travel across the PCIe bus at only **~32–64 GB/s**, slowing inference down by 10x to 50x. |
| **Tile-Based Execution** | GPU kernels split huge matrix multiplications into smaller "tiles" that fit into ultra-fast on-chip SRAM (shared memory/registers). VRAM acts as the staging reservoir that keeps these tiles continuously fed without stalling the cores. |
| **Batching Throughput** | Processing multiple requests simultaneously (batching) turns vector-matrix multiplication into dense matrix-matrix multiplication, maximizing GPU utilization. More VRAM allows larger batch sizes and higher overall throughput. |

---

## 3. Practical Consequences of Insufficient VRAM

1. **Out-of-Memory (OOM) Crash:** If the initial model weights plus runtime buffers exceed total VRAM capacity, the framework immediately halts execution.
2. **Layer Offloading Slowdowns:** Inference engines can split layers between GPU VRAM and CPU RAM, causing token generation speeds to drop from dozens of tokens per second to a crawl.
3. **Forced Quantization:** To fit a model into limited VRAM, you must compress weights (e.g., from FP16 down to INT4), which saves memory at the cost of slight accuracy degradation.

--- 

# 행렬 곱셈(Matrix Multiplication)과 AI 추론(Inference)에서 VRAM 용량이 중요한 이유

**VRAM 용량은 모델 가중치(Weights), 중간 활성화 값(Activations), 그리고 KV 캐시가 느린 시스템 RAM이나 디스크로 밀려나지 않고 초고속 GPU 메모리 내부에 상주할 수 있는지를 결정합니다.**

AI 추론은 본질적으로 거대한 행렬 곱셈의 연속입니다. VRAM이 부족하면 데이터가 PCIe 버스를 통해 이동해야 하므로 심각한 속도 저하(병목 현상)가 발생하거나, 메모리 부족(OOM, Out-Of-Memory) 오류로 인해 프로그램이 즉시 중단됩니다.

---

## 1. AI 추론 시 VRAM이 사용되는 주요 영역

추론 과정에서 VRAM은 크게 세 가지 영역으로 나뉘어 사용됩니다.

* **모델 가중치 (Model Weights):** 추론을 시작하기 전 메모리에 적재되는 정적 파라미터(행렬)입니다. 예를 들어, FP16(파라미터당 2바이트) 정밀도의 7B(70억) 파라미터 모델은 실행 전 대기 상태만으로도 약 14GB의 VRAM을 차지합니다.
* **KV 캐시 (Key-Value Cache):** 트랜스포머(Transformer) 모델에서는 새로운 토큰을 생성할 때마다 이전 토큰의 연산을 반복하지 않기 위해 계산 결과를 VRAM에 저장해 둡니다. 컨텍스트 길이(Context Length)나 배치 크기(Batch Size)가 커질수록 KV 캐시 크기도 선형적으로 증가하며 막대한 VRAM을 소모합니다.
* **중간 활성화 값 및 작업 공간 (Activations & Workspaces):** 순전파(Forward Pass) 과정에서 생성되는 임시 행렬과 연산 라이브러리(cuBLAS, FlashAttention 등)가 사용하는 스크래치패드(Scratchpad) 공간이 VRAM 내에 필요합니다.

---

## 2. 행렬 곱셈에 대용량 로컬 VRAM이 필수적인 이유

| 구분 | 행렬 곱셈 및 AI 추론에 미치는 영향 |
| :--- | :--- |
| **메모리 대역폭 vs 연산 속도** | 최신 GPU는 메모리에서 데이터를 읽어오는 속도보다 텐서 코어(Tensor Cores)로 행렬 연산을 처리하는 속도가 훨씬 빠릅니다. 따라서 추론은 대부분 **메모리 대역폭 병목(Memory-Bandwidth Bound)** 상태에 놓이며, VRAM에서 연산 유닛으로 행렬을 얼마나 빠르게 공급하느냐가 전체 속도를 좌우합니다. |
| **PCIe 버스 병목 현상** | 고성능 VRAM(GDDR6X, HBM3 등)은 **초당 500GB ~ 3TB 이상**의 속도로 데이터를 전송합니다. 반면 데이터가 VRAM을 넘쳐 시스템 RAM으로 이동하면 **초당 약 32~64GB** 수준의 PCIe 버스를 거쳐야 하므로 추론 속도가 10배에서 50배까지 급감합니다. |
| **타일 기반 연산 (Tile-Based Execution)** | GPU 커널은 거대한 행렬 곱셈을 초고속 온칩 SRAM(공유 메모리/레지스터)에 들어갈 수 있는 작은 '타일(Tile)' 단위로 쪼개어 처리합니다. VRAM은 코어가 유휴 상태에 빠지지 않도록 이 타일들을 끊임없이 공급하는 저장소 역할을 합니다. |
| **배치 처리(Batching) 처리량** | 여러 요청을 동시에 처리(Batching)하면 벡터-행렬 곱셈이 밀집 행렬-행렬 곱셈(Dense Matrix-Matrix Multiplication)으로 전환되어 GPU 활용률이 극대화됩니다. VRAM이 클수록 더 큰 배치 크기를 설정할 수 있어 전체 처리량(Throughput)이 높아집니다. |

---

## 3. VRAM 부족 시 발생하는 실제 문제들

1. **메모리 부족(OOM) 크래시:** 초기 모델 가중치와 런타임 버퍼의 합이 전체 VRAM 용량을 초과하면 프레임워크가 즉시 실행을 중단합니다.
2. **레이어 오프로딩(Layer Offloading)으로 인한 속도 저하:** 추론 엔진이 모델의 일부 레이어를 GPU VRAM과 CPU RAM에 나누어 올릴 수 있지만, 이 경우 토큰 생성 속도가 초당 수십 개 수준에서 극도로 느려집니다.
3. **강제 양자화(Quantization) 필요:** 제한된 VRAM에 모델을 맞추기 위해 가중치를 압축(예: FP16에서 INT4로 변환)해야 하며, 이 과정에서 약간의 정확도 손실이 발생할 수 있습니다.

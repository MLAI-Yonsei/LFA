## 설치

메인 `README.md` 파일의 설치 안내에 따라 데이터셋을 준비하고 필요한 파이썬 라이브러리를 설치해 주십시오.

## 실험 실행 방법

이 프로젝트는 `dassl` 프레임워크를 사용합니다. 모든 실험은 파이썬 소스 코드를 직접 수정할 필요 없이, 셸 스크립트를 통해 설정하고 실행할 수 있습니다.

### 1. 셸 스크립트 경로 설정

학습이나 평가를 실행하기 전에, 데이터셋의 위치와 결과물을 저장할 위치를 지정해야 합니다.

`scripts/{TRAINER_NAME}/` 폴더 안에 있는 셸 스크립트(예: `scripts/lfa/train.sh`)를 열고, **상단에 있는 두 변수를 수정**해 주십시오:

```sh
# scripts/{TRAINER_NAME}/train.sh

# 사용자 경로 설정
DATA_DIR=/path/to/your/datasets
OUTPUT_DIR=/path/to/your/output_dir
...
```

### 2. 모델 학습

`train_regular.sh` 스크립트를 사용하여 11개 모든 데이터셋에 대해 모델을 학습시킬 수 있습니다.

**사용법:**
```sh
# 기본 형식
bash train_regular.sh <SEED> <GPU_ID> <TRAINER>

# 예시: LFA 모델을 seed 1, GPU 0번으로 학습
bash train_regular.sh 1 0 lfa
```

-   `<SEED>`: 재현성을 위한 랜덤 시드 (예: 1, 2, 3).
-   `<GPU_ID>`: 사용할 GPU 번호 (예: 0).
-   `<TRAINER>`: 사용할 트레이너의 이름. 사용 가능한 옵션:
    -   `lfa`: 기본 LFA 모델.
    -   `lpclip`: CLIP의 projection 레이어에 대한 Linear Probing.
    -   `lfa_clip_adapter`: 사전 학습된 CLIP-Adapter 모델 위에 LFA를 적용.
    -   `lfa_coop`: 사전 학습된 CoOp 모델 위에 LFA를 적용.
    -   `lfa_maple`: 사전 학습된 MaPLe 모델 위에 LFA를 적용.

#### `lfa_*` 모델 사용 시 중요사항

`lfa_coop`, `lfa_maple`, `lfa_clip_adapter`와 같은 모델들은 기반이 되는 사전 학습 모델이 필요합니다. 커맨드 라인에서 **사전 학습된 모델의 체크포인트 디렉토리 전체 경로**를 반드시 지정해야 합니다.

**`lfa_coop` 모델 학습 예시:**
```sh
bash train_regular.sh 1 0 lfa_coop TRAINER.LFA.PRETRAINED_MODEL_PATH /path/to/your/pretrained/coop/model_dir
```
경로는 사전 학습된 모델의 `model-best.pth.tar` 파일이 들어있는 디렉토리를 가리켜야 합니다.

### 3. 모델 평가

학습된 모델을 평가하려면 `test_regular.sh` 스크립트를 사용합니다. 이 스크립트는 학습 시 생성된 모델 디렉토리를 자동으로 찾아 평가를 진행합니다.

**사용법:**
```sh
# 기본 형식
bash test_regular.sh <SEED> <GPU_ID> <TRAINER>

# 예시: seed 1로 학습된 LFA 모델을 GPU 0번으로 평가
bash test_regular.sh 1 0 lfa
```

### 4. 제로샷(Zero-Shot) 평가

CLIP 모델의 제로샷 성능을 평가하려면 `zeroshot.sh` 스크립트를 사용합니다.

**사용법:**
```sh
# 기본 형식
bash scripts/zsclip/zeroshot.sh <DATASET> <SEED> <TRAINER> <GPU_ID>

# 예시: Food101 데이터셋에 대해 ZeroshotCLIP2 모델 평가
bash scripts/zsclip/zeroshot.sh food101 1 ZeroshotCLIP2 0
```
-   `<TRAINER>`는 `ZeroshotCLIP` (단일 프롬프트) 또는 `ZeroshotCLIP2` (프롬프트 앙상블)를 사용할 수 있습니다.
-   **참고:** `zeroshot.sh` 스크립트 내부의 `DATA_DIR`과 `OUTPUT_DIR` 변수는 직접 수정해야 합니다.

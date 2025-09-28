## Domain Generalization 실험

이 디렉토리의 코드는 `DomainBed` 프레임워크를 사용하여 도메인 일반화(Domain Generalization) 성능을 측정합니다.

### 단일 실험 실행

특정 알고리즘과 데이터셋으로 하나의 실험을 실행할 때 사용합니다.

```sh
python -m domainbed.scripts.train \
       --data_dir /path/to/your/datasets \
       --output_dir /path/to/your/output_dir \
       --algorithm CLIP_LFA \
       --dataset PACS \
       --test_envs 0 \
       --hparams '{"clip_backbone": "ViT-B/16", "beta": 0.9}'
```

-   `--data_dir`: 데이터셋이 저장된 경로를 지정합니다.
-   `--output_dir`: 실험 결과(로그, 모델 체크포인트)가 저장될 경로를 지정합니다.
-   `--algorithm`: 실행할 알고리즘을 선택합니다. (예: `CLIP_LFA`, `LPCLIP`, `DPLCLIP`)
-   `--dataset`: 사용할 데이터셋을 선택합니다. (예: `PACS`, `VLCS`, `OfficeHome`)
-   `--test_envs`: 테스트 환경(도메인)의 인덱스를 지정합니다. `PACS`의 경우 0, 1, 2, 3 중 하나를 선택할 수 있습니다.
-   `--hparams`: JSON 형식으로 하이퍼파라미터를 직접 지정할 수 있습니다.

### 전체 실험 실행 (Sweep)

여러 데이터셋, 알고리즘, 시드 조합으로 전체 실험을 자동으로 실행할 때 사용합니다.

```sh
python -m domainbed.scripts.sweep launch \
       --data_dir /path/to/your/datasets \
       --output_dir /path/to/your/sweep_output_dir \
       --algorithms CLIP_LFA \
       --datasets PACS VLCS OfficeHome \
       --command_launcher local \
       --single_test_envs \
       --n_trials 3 \
       --n_hparams 5 \
       --hparams '{"clip_backbone": "ViT-B/16"}'
```

-   `--algorithms`, `--datasets`: 실험을 진행할 알고리즘과 데이터셋 목록을 지정합니다.
-   `--command_launcher`: 실험을 실행할 방식을 선택합니다.
    -   `local`: 단일 머신에서 순차적으로 실행합니다.
    -   `multi_gpu`: 여러 GPU를 사용하여 병렬로 실행합니다.
-   `--single_test_envs`: 각 데이터셋의 모든 도메인을 한 번씩 테스트 환경으로 사용하여 실험을 생성합니다.
-   `--n_trials`: 각 실험을 몇 개의 다른 시드(trial seed)로 반복할지 지정합니다.
-   `--n_hparams`: 각 실험에 대해 몇 개의 하이퍼파라미터 조합을 탐색할지 지정합니다.

### 성능 결과 확인

Sweep 실행이 완료된 후, `collect_results` 스크립트를 사용하여 성능을 요약하고 모델 선택 방법론에 따른 최종 결과를 확인할 수 있습니다.

```sh
python -m domainbed.scripts.collect_results --input_dir /path/to/your/sweep_output_dir/
```

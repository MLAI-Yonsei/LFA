# Table 2 · Few-shot accuracy

Use the [dataset preparation guide](../../docs/DATASETS.md) and [few-shot dependencies](../../reproductions/requirements.txt). The main launcher runs the [native trainers](../../few_shot/train.py) with the vendored Dassl version. Set `LFA_PYTHON` to the selected Python environment and `DATA` to the absolute dataset path. Set `LFA_CLIP_CACHE_DIR` to a directory containing the OpenAI weights to reuse them.

The first run of `CLIP_Adapter` or `LFAonCLIP_Adapter` uses Git to fetch the
[pinned upstream trainer](https://github.com/gaopengcuhk/CLIP-Adapter/tree/08d07f8b2ecafc6f1479fe636b26d464d7a5574e)
into `work/third_party/`. Later runs reuse that checkout.

Run from the repository root. The following example trains CLIP-Adapter on DTD for seed 1.

```bash
bash experiments/table2/run.sh \
  --root "$DATA" --trainer CLIP_Adapter --seed 1 \
  --dataset-config-file few_shot/configs/datasets/dtd.yaml \
  --config-file few_shot/configs/trainers/CLIP_Adapter/mom_lr35e-3_B4_ep40.yaml \
  --output-dir work/table2/dtd/CLIP_Adapter/seed1 \
  DATASET.NUM_SHOTS 16 TEST.FINAL_MODEL last_step
```

Use the corresponding [dataset and trainer YAMLs](../../few_shot/configs) for the other runs. Keep the checkpoint and the final test log for each seed. For `LFAonCLIP_Adapter` or `LFAonMaPLe`, pass the baseline's output directory as `TRAINER.LFA.BASE_MODEL_DIR` and its epoch as `TRAINER.LFA.BASE_EPOCH`. Match the dataset and seed. The baseline epoch is 40 for CLIP-Adapter and 5 for MaPLe.

The other adaptation families have their own entry points.

| Methods | Execution and checkpoints |
|---|---|
| SiM and SiM + LFA | [SiM guide](../../sim_lfa/README.md) |
| ProLIP and ProLIP + LFA | [ProLIP guide](../../reproductions/README.md) |
| CLIP-SVD and CLIP-SVD + LFA | [CLIP-SVD guide](../../reproductions/README.md) |

Use the exact configurations, support splits, and source revision recorded with the original run when comparing per-seed results.

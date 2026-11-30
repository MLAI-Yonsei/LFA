# Table 1 · DomainBed accuracy

Use the [DomainBed models](../../domain_generalization/domainbed/algorithms.py) and [dataset setup](../../domain_generalization/readme.md). The Table 3 [requirements](../table3/requirements.txt) provide a tested environment for the local DomainBed code. Set `LFA_PYTHON` to the Python environment selected for the accuracy experiment.

Run from the repository root. For the full search and final evaluation, set `ASSETS` to a directory containing the prepared `data/` and `weights/` from [Table 3 input preparation](../table3/README.md).

```bash
bash experiments/table1/run.sh reproduce --assets-dir "$ASSETS" --work-dir work/table1/pattern_recognition_2026
```

[config.yaml](config.yaml) records the datasets, seeds, the five random configurations per trial, and the training lengths. The runner saves logs for all search candidates and checkpoints for the selected final runs. For QLoRA + LFA it uses the saved QLoRA checkpoint from the same held-out domain and trial. The summary writes `table1_trials.csv` and `table1.csv`.

For manual runs, set `DATA` to the prepared DomainBed data directory and `CLIP_WEIGHTS` to an absolute path to the OpenAI ViT-B/16 checkpoint.

```bash
hparams=$(printf '{"clip_backbone":"%s"}' "$CLIP_WEIGHTS")
bash experiments/table1/run.sh sweep launch \
  --data_dir "$DATA" --output_dir "$PWD/work/table1/search" \
  --datasets VLCS PACS OfficeHome TerraIncognita DomainNet \
  --algorithms CLIP_LFA --single_test_envs --command_launcher local \
  --n_trials 3 --n_hparams 5 --n_hparams_from 1 --find_hparams 1 --hparams "$hparams"
```

`run.sh list_top_hparams` takes the sweep directory, dataset, algorithm, and held-out domain. Use the IID validation ranking to choose the configuration per trial. Pass the recorded seed, trial seed, hyperparameter seed and overrides to `run.sh train` with `--test_hparams 1 --steps 5001`, using a dedicated output directory per run. Use `run.sh collect_results --input_dir <runs>` to aggregate the per-domain results.

Change `--algorithms` for DPLCLIP, CLIP_QLoRA, or CLIP_QLoRA_LFA. Supply `qlora_model` as an absolute Hugging Face snapshot path when using a local QLoRA checkpoint. Some reference rows in the paper are cited results.

Keep the resolved arguments and hyperparameters in `out.txt` and `results.jsonl`, and the selected model in `IID_best.pkl`. For prior runs, use the exact source revision and environment recorded on the original run host.

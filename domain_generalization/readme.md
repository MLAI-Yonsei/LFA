## DG experiment scripts.

Table 1 uses these training and evaluation entry points. Prepare the five datasets as described in the [root README](../README.md) and run the commands below from this directory. The [DomainBed benchmark environment](../experiments/table3/requirements.txt) lists the dependencies used for the current efficiency runs.

For the fixed-workload measurements in Table 3, see the [adaptation cost benchmark](../experiments/table3/README.md).

### Experimenting on the given environment.
> 💡 This paragraph has been borrowed directly from [DPLCLIP's](https://github.com/shogi880/DPLCLIP/blob/master/README.md) official repository.
```sh    
python -m domainbed.scripts.train \
       --data_dir /my/datasets/path \
       --output_dir /my/output_dir/path \
       --algorithm ALGORITHM \
       --dataset DATASET \
       --hparams "{\"clip_backbone\": \"ViT-B/16\"}" 
```
Note: change ` --algorithms ALGORITHM --dataset DATASET` for different experiments.

### Experimenting on the random environments.
```sh
python -m domainbed.scripts.sweep launch \
       --data_dir /my/datasets/path \
       --output_dir /my/output_dir/path \
       --algorithms ALGORITHM \
       --datasets DATASET \
       --command_launcher local \
       --single_test_envs \
       --n_trials 3 \
       --n_hparams 5 \
       --find_hparams 1 \
       --test_hparams 0 \
       --hparams "{\"clip_backbone\": \"ViT-B/16\"}"
	
```
Note: if you want to use multi-gpu, change ` --command_launcher local` to ` --command_launcher multi_gpu`.
- you can use `--find_hparams 0 --test_hparams 0` for the original Domainbed benchmark's training and validation. However, this method is inefficient, so we suggest the following find-test methodology:
  1. set `--find_hparams 1`. the train step is fixed to 3001, and only the training-domain validation splits are used to select `hparams_seed` and `trial_seed`.
  2. Inspect the IID validation ranking per trial with `domainbed.scripts.list_top_hparams` and the sweep directory, dataset, algorithm and held-out domain. Train the chosen configuration with `domainbed.scripts.train` using the selected `--hparams_seed` and `--trial_seed`, the recorded `--seed`, and `--find_hparams 0 --test_hparams 1 --steps 5001`. The held-out accuracy is recorded as `env{test}_in`.
  - while the logic is the same, this approach is more efficient.

### Print performance based on model selection methods.
```sh
python -m domainbed.scripts.collect_results --input_dir /my/output_dir/path/
```

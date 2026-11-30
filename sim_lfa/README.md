# SiM + LFA

This directory provides the SiM baseline and its Full, Both-last-only, and
Text-last-only LFA variants, with optional ridge refitting.

## What is trained

1. Frozen CLIP ViT-B/16 supplies similarities to **1,000 ImageNet source prompts**,
   each `a photo of a {source class}.` A ridge classifier is fitted to the target
   support labels. This is the plain SiM baseline.
2. Initialize LFA's value projections from CLIP and its classifier from that
   same-support ridge solution. Jointly train the LFA head and classifier using
   cross entropy. CLIP stays frozen. `full` accesses all 12 layers of both encoders;
   `last` is the **Both-last-only control**, not Text-last-only.
   `text_last` retains all image layers and restricts only the text layers; this
   setting is used for the Cars and Aircraft ablation.
3. Optionally fit a fresh ridge classifier on the learned LFA similarities. This
   **refit is our extension, not a step of the original SiM recipe**. `--refit both`
   evaluates both the joint classifier (`no_refit`) and refitted classifier
   (`with_refit`). `--refit none` evaluates only the joint classifier.

Target class names in the manifests are metadata, never text prompts. No CLIP
logit scale is used in LFA's source similarities. The original plain-SiM
evaluation uses fp16 operations, including a common
positive factor of 100 before the classifier; this factor is not a learned
parameter and does not change the exact-arithmetic argmax.

## Environment

Use Python 3.11, a compatible PyTorch/torchvision pair, and CUDA.
The experiments use PyTorch 2.10 / CUDA 12.8 on RTX A6000. Install PyTorch following
its official installation instructions, then, from the repository root:

```sh
python -m pip install -r sim_lfa/requirements.txt
python -m unittest sim_lfa.test_head
```

The standalone SiM entry points do not need Dassl. They import the vendored
`few_shot/clip` implementation; do not replace it with a different CLIP package.
Feature extraction requires CUDA for the fp16 baseline path.

Obtain the OpenAI ViT-B/16 JIT checkpoint, `ViT-B-16.pt`, using CLIP's official
download link in `few_shot/clip/clip.py`. Its SHA-256 must be
`5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`.

## Reproduce one dataset

The bundled `splits/pool_*.json` contain ordered public train/test image lists,
labels, and hashes, **not image files**. Obtain the corresponding datasets
following `docs/DATASETS.md` and place them below your data root with these
relative paths. Support sets are sampled from public splits using the protocol
below; they are not asserted to match the paper's original support image lists.

Run from the repository root. Replace the example paths with your own. Store
`work` on a volume with sufficient space; layer caches are approximately
36 KiB per image, plus final features. One source cache is shared by all datasets.

```sh
python -m sim_lfa.prepare \
  --pool sim_lfa/splits/pool_dtd.json --output work/manifests

CUDA_VISIBLE_DEVICES=0 python -m sim_lfa.cache --stage source \
  --checkpoint /path/to/ViT-B-16.pt --output work/source.pt

CUDA_VISIBLE_DEVICES=0 python -m sim_lfa.cache --stage images \
  --checkpoint /path/to/ViT-B-16.pt --source work/source.pt \
  --data-root /path/to/datasets \
  --manifest work/manifests/sim_support_dtd_draw*.json \
  --output work/features/dtd

CUDA_VISIBLE_DEVICES=0 python -m sim_lfa.train --variant sim \
  --manifest work/manifests/sim_support_dtd_draw1.json \
  --sim-features work/features/dtd/final.pt --output work/results/sim/dtd/draw1

CUDA_VISIBLE_DEVICES=0 python -m sim_lfa.train --variant full --refit both \
  --manifest work/manifests/sim_support_dtd_draw1.json \
  --features work/features/dtd --source work/source.pt \
  --baseline work/results/sim/dtd/draw1/baseline.pt \
  --output work/results/full/dtd/draw1

CUDA_VISIBLE_DEVICES=0 python -m sim_lfa.train --variant last --refit both \
  --manifest work/manifests/sim_support_dtd_draw1.json \
  --features work/features/dtd --source work/source.pt \
  --baseline work/results/sim/dtd/draw1/baseline.pt \
  --output work/results/last/dtd/draw1
```

Repeat the three training commands for draws 1–10 and each dataset. Different
draws/variants may run independently on different GPUs, sharing read-only caches.
Use a separate output directory per run. No GPU number is hardcoded in Python.
A saved `drawN.pt` containing
`W` and `support_hash` can also be passed as `--baseline`.

## Protocol and resume

- 16 shots/class; 10 draws: `default_rng(1)` generates a sampling seed in
  `[0, 10000)` per draw, followed by per-class sampling without replacement.
- Fixed bicubic resize/center crop to 224; no random image augmentation.
- Image layer features: fp32 CLS after `ln_post`; text: fp16 EOT after
  `ln_final`, promoted to fp32 for the LFA head.
- Adam, LR 5e-6, betas (0.9, 0.999), epsilon 1e-8, zero weight decay,
  constant LR, 100 epochs, batch 32 including the last partial batch.
- Dropout 0.2, cross-text branch weight 0.9, fp32 head, no AMP/TF32.
- Ridge: CPU fp32 solve, lambda 0.1, no intercept, **sum** objective.
  Plain SiM's initial fit uses four CPU threads; the LFA refit uses two.
- Select the final epoch; no test-set hyperparameter or epoch selection.
- Reset training RNG to the support draw index, paired across variants.

RNG resetting, partial batches, Adam defaults, cached-feature precision, and
refitting are specified above. Changing them produces a different protocol.

Training saves `joint.pt` with optimizer/RNG state every 5 epochs and at a planned
stop. Rerun the same command to resume. `--limit-epochs 1` permits a short smoke
run without changing the target 100-epoch schedule. Checkpoints contain the joint
classifier **before** refitting; `refitted_ridge.pt` is separate. Outputs include
`result.json`, per-epoch losses, sample predictions, and support/cache identities.
Feature caching skips completed stages; an interrupted layer-extraction stage
restarts that stage. Treat caches as immutable once training begins.

For evaluation without training, use `python -m sim_lfa.evaluate` with
`--checkpoint`, `--manifest`, `--features`, `--source`, `--variant`, and a new
`--output` directory. Add `--ridge` to evaluate a saved refitted classifier as
well. Checkpoints containing NumPy RNG state need
`--trusted-legacy-checkpoint`; use this flag only for your own trusted files.
The command verifies support, test order, feature identity, and source hashes.

## Results

Each number is the unweighted mean over 10 datasets, with 10 support draws
per dataset under the protocol above.

| Method | Mean accuracy (%) |
|---|---:|
| Plain SiM | 78.6360 |
| SiM + Both-last, no refit | 75.5151 |
| SiM + Full LFA, no refit | 76.3675 |
| SiM + Both-last, with refit | 78.6754 |
| SiM + Full LFA, with refit | 79.6420 |

Full minus Both-last is +0.8524 percentage points without refit and +0.9666 with
refit. Full without refit is below plain SiM; do not omit that distinction when
describing improvement. Per-dataset summaries and dispersion are in
`reference_results.json`. The `text_last` model is included, but the table above
does not contain its results. Downstream margin-analysis scripts are outside
the scope of this training package.

## Attribution

- LFA: [`few_shot/trainers/lfa.py`](../few_shot/trainers/lfa.py).
- SiM: [MaxZanella/vocabulary-free-FSL](https://github.com/MaxZanella/vocabulary-free-FSL),
  commit `46b253fd8c110689948e201b4ef8590d201df1d9`.
- The source vocabulary is extracted from that commit's `datasets/imagenet.py`.
  Its upstream AGPL-3.0 license is preserved in `licenses/SiM-AGPL-3.0.txt`.
  This notice does not assign a new blanket license to the inherited LFA tree.

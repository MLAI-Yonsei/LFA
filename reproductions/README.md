# ProLIP and CLIP-SVD experiments

This directory provides ProLIP and CLIP-SVD baselines and their Full and
Text-last-only LFA variants. It includes training, evaluation, checkpoint
resumption, and shared support image lists.

## Methods and results

| Method | Mean accuracy (%) | LFA integration |
|---|---:|---|
| ProLIP | 81.8744 | Original learned visual projection |
| ProLIP + Full LFA | 81.9706 | Initialize LFA image V from the learned projection, then train native LFA |
| ProLIP + Text-last LFA | 82.0232 | Same initialization, final text layer only; all image layers retained |
| CLIP-SVD | 84.2224 | Adapt singular values in both encoders |
| CLIP-SVD + Full LFA | 84.6833 | Freeze the adapted encoders; aggregate their layer features with LFA |
| CLIP-SVD + Text-last LFA | 84.7975 | Same frozen adapted encoders, final text layer only |

These are unweighted means across the ten datasets. ProLIP
averages the **four prespecified learning rates**, then the three support seeds;
it does not choose the best rate or ensemble predictions. CLIP-SVD uses three
support seeds. Per-dataset values and dispersion are in each method's
`reference_results.json`.

The ProLIP projector is **an initialization**, not a frozen constraint: its copy
becomes LFA's trainable image value matrix. The ProLIP source checkpoint is not
overwritten. CLIP-SVD's learned encoder parameters remain frozen during LFA
training. In both cases, Full/Text-last heads, optimizers, and schedules are
independent; sharing a deterministic backbone forward avoids repeated work.

## Environment and workspace

Run commands from the repository root using Python 3.11, PyTorch 2.10 and a
compatible torchvision/CUDA installation (CUDA 12.8).

```sh
python -m pip install -r reproductions/requirements.txt

export LFA_RUN_ROOT=/path/to/output_volume/lfa_transfer
export CUDA_VISIBLE_DEVICES=0
python -m reproductions.setup \
  --data-root /path/to/datasets --checkpoint /path/to/ViT-B-16.pt
```

Select an available GPU yourself; Python contains no fixed physical GPU list.
Use a separate output workspace for a changed protocol. Generated files go
under `LFA_RUN_ROOT`, which can be on NAS. The setup command checks the original
OpenAI ViT-B/16 checkpoint hash and records code identities. It does not copy
datasets or pretrained weights. Data layout follows `docs/DATASETS.md` and the
relative image paths in `reproductions/splits/`.

The bundled dataset lists specify support and test order for 16 shots/class
and seeds 1–3. Support images are sampled from public splits and are not
asserted to match the paper's original support lists. They differ from the ten
SiM support draws, which are distributed separately under `sim_lfa/`.

## ProLIP, then ProLIP + LFA

The ProLIP baseline commands use Git to fetch the
[pinned upstream source](https://github.com/astra-vision/ProLIP/tree/b43e795cbf0b53a9b0aa83cf4f47d9755896ba6f)
into `work/third_party/` on first use. Subsequent runs reuse the checkout.

Example for DTD; repeat for the other datasets listed in the CLI help:

```sh
# Original fixed-LR baseline and 300 augmented feature views for each support.
for seed in 1 2 3; do
  python -m reproductions.prolip.train --dataset dtd --seed "$seed"
done

# Train the other three source learning rates and report the four-rate mean.
python -m reproductions.prolip.train_lr_average --dataset dtd

# Stage two: eight independent heads (four rates × Full/Text-last) per seed.
for seed in 1 2 3; do
  python -m reproductions.prolip.prepare_lfa --dataset dtd --seed "$seed"
  python -m reproductions.prolip.train_lfa --dataset dtd --seed "$seed"
done
```

ProLIP trains only the visual projection with Adam, epsilon 1e-4, cosine LR,
300 updates and 300 augmented support views, regularization lambda 1/16,
and learning rates `{1e-5, 1e-4, 1e-3, 1e-2}`. Augmentation uses random resized
crop with scale `(0.5, 1)` and horizontal flip. The source CLIP precision and
fixed text classifier follow the upstream ProLIP implementation.
The 300 feature views are generated at runtime and can occupy substantial
storage/RAM; none are included in the repository.

LFA uses the native 100-epoch recipe (200 for EuroSAT), batch size 32, SGD
LR 0.002, momentum 0.1, weight decay 0.0005, native warmup/cosine schedule,
dropout 0.2 and beta 0.9. All original LFA Q/K/V matrices are trainable. There
is no added projection anchoring, residual gate, or score ensemble.

LFA saves each epoch and resumes from its own workspace checkpoints. ProLIP
resumes completed feature views; interrupted projection fitting restarts that
short fitting stage. `--smoke` uses three views/updates in separate output files
and is only a functional check, never a benchmark result.

## CLIP-SVD, then CLIP-SVD + LFA

```sh
# One task-independent SVD basis shared by all datasets/seeds.
python -m reproductions.clip_svd.prepare

# Verify two updates against the public optimizer, resume, and LFA integration.
# This uses the Caltech101 seed-1 support and is required before production runs.
python -m reproductions.clip_svd.verify_svd

for seed in 1 2 3; do
  python -m reproductions.clip_svd.train_svd --dataset dtd --seed "$seed"
  python -m reproductions.clip_svd.train_svd_lfa --dataset dtd --seed "$seed"
done
```

CLIP-SVD trains 92,160 singular-value parameters with the public per-dataset
configuration, 3,200 updates, batch size 32, AdamW and cosine LR to 1e-6.
Training uses FP32 parameters with FP16 autocast and no GradScaler, matching
the public recipe. Test evaluation retains its original asymmetric
autocast scopes. Its random resized crop scale is `(0.08, 1)`.

Before LFA training, the adapted text and visual layer features are captured
from both frozen encoders. The original SVD prediction path is checked against
**every saved baseline test logit**. Full and Text-last LFA then use the native
LFA recipe above. Each epoch also checks that the SVD backbone has no trainable
parameters or gradients, and its state is checked after training.

The SVD basis and optimizer checkpoints use Python pickle, as required for their saved model and RNG state. Load only your own generated or otherwise trusted files. The basis is
stored once; per-run checkpoints store singular values and optimizer/RNG state.

## Dependencies

- Original ProLIP: `astra-vision/ProLIP`, commit
  `b43e795cbf0b53a9b0aa83cf4f47d9755896ba6f`.
- Original CLIP-SVD: `HealthX-Lab/CLIP-SVD`, commit
  `fd0983746065ffbf5432ab3a3e465ba896f25d87`.
- Dassl: `KaiyangZhou/Dassl.pytorch`, commit
  `c61a1b570ac6333bd50fb5ae06aea59002fb20bb`, with the
  PyTorch 2.10 scheduler compatibility fix (removed obsolete `verbose` argument).
- LFA: the repository's `few_shot/` implementation.

`third_party/` contains the CLIP-SVD and Dassl code and their upstream notices.
Workspace paths and GPU selection are configured by the user. Resume an existing
workspace with the source revision matching its recorded protocol hashes.

Training data, feature caches, full prediction arrays, learned projectors, SVD
bases, and trained checkpoints are not uploaded. The SiM implementation and its
optional final refit remain separate in `sim_lfa/`.

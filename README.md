# Layer-wise Feature Aggregation for Frozen CLIP Adaptation

Code for "Layer-wise Feature Aggregation for Frozen CLIP Adaptation".

Layer-wise Feature Aggregation (LFA) is a lightweight module that reads the hidden states of all layers of a frozen CLIP backbone.
For each encoder, an attention whose query comes from the final layer weights the per-layer [CLS] (image) or [EOT] (text) features; in addition, the final image feature queries the layers of the text encoder, so that the text representation of a class prompt depends on the image.
The two text branches are combined at the level of similarities with weight `beta = 0.9`.
Only the attention matrices are trained and no gradient passes through the backbone, so the layer features can be cached when the inputs are fixed.

![structure](images/structure.png)

*Overview of LFA (Figure 2 of the paper). The two text branches are combined at the level of similarities after L2 normalization.*

---
# Contents

| Folder | What it contains |
|---|---|
| [`analysis/`](analysis/) | Single-layer probes and error-case analysis on DomainNet. |
| [`docs/`](docs/) | Dataset preparation, source references, and provenance. |
| [`domain_generalization/`](domain_generalization/) | Shared DomainBed models and training, evaluation, and sweep scripts. |
| [`experiments/`](experiments/) | Table 1–3 run instructions and entry points in `table1/`, `table2/`, and `table3/`. |
| [`few_shot/`](few_shot/) | Few-shot trainers, dataset loaders, YAML configurations, and scripts. |
| [`images/`](images/) | Architecture and analysis figures used in the documentation. |
| [`reproductions/`](reproductions/) | ProLIP and CLIP-SVD experiments, few-shot split manifests, and vendored dependencies. |
| [`sim_lfa/`](sim_lfa/) | SiM and SiM + LFA training, evaluation, and support draws. |

## Paper experiment entry points

| Pattern Recognition 2026 table | Code and execution instructions |
|---|---|
| Table 1 · DomainBed accuracy | [`experiments/table1/`](experiments/table1/README.md) |
| Table 2 · Few-shot accuracy | [`experiments/table2/`](experiments/table2/README.md) |
| Table 3 · DomainBed adaptation cost | [`experiments/table3/`](experiments/table3/README.md) |

Notes on the baselines and the training recipe:
- `LinearProbingCLIP` (few-shot) fine-tunes CLIP's image projection against the fixed zero-shot text classifier; the text features are computed once, so the text projection receives no gradient. `LPCLIP` (DomainBed) tunes both the image and the text projection.
- The few-shot recipe uses random resized crop and horizontal flip, so image features are recomputed by the frozen backbone at every step; text-layer features are computed once.
- Few-shot setting: ViT-B/16, 16 shots, seeds 1-3, SGD (lr 2e-3, momentum 0.1, weight decay 5e-4, cosine schedule), batch size 32, 100 epochs (200 for EuroSAT), evaluation at the final epoch (`configs/trainers/LFA/mom_lr2e-3_B32_ep100.yaml`).

---
# Layer-access and prompt controls (few-shot)

The controls of the paper (CLIP + LFA with class-name prompts) are selected with environment variables; leaving them unset runs full LFA.

| Variable | Value | Effect |
|---|---|---|
| `LFA_ABL` | `last_only` | final layer of both encoders |
| | `text_last` / `visual_last` | final layer of the text / image encoder only |
| | `const_q` | learned constant query for the text cross-attention (removes image conditioning) |
| | `beta1` | cross-attention branch only (`beta = 1`) |
| | `text_uniform` / `text_static` | text-layer weights fixed to `1/L` / a learned, input-independent softmax vector per text branch |
| `LFA_PROMPT` | `bare` | class name only (`"{class}."`) instead of the dataset template |

Example (from `few_shot/`):
```sh
LFA_ABL=text_last bash scripts/lfa/train.sh dtd 1 16 0 32 100
LFA_PROMPT=bare bash scripts/lfa/train.sh dtd 1 16 0 32 100
```
Arguments of `scripts/lfa/train.sh`: dataset, seed, shots, GPU id, batch size, epochs (set `DATA` and `DIR` in the script).

---
# Usage

## Installation
- Install PyTorch ([pytorch.org](https://pytorch.org/)) and [Dassl.pytorch](https://github.com/KaiyangZhou/Dassl.pytorch).
- Install the remaining requirements:
```sh
pip install -r requirements.txt
```

## Data preparation

### DomainBed datasets (domain generalization)
Following [DPLCLIP](https://github.com/shogi880/DPLCLIP/blob/master/README.md):
```sh
python -m domainbed.scripts.download --data_dir=/my/datasets/path --dataset pacs
```
Change `--dataset pacs` for the other datasets (e.g., `vlcs`, `office_home`, `terra_incognita`, `domain_net`).

### Few-shot datasets
Following [CoOp](https://github.com/KaiyangZhou/CoOp/blob/main/DATASETS.md), see [DATASETS.md](docs/DATASETS.md).

## Training and evaluation
- Domain generalization: [domain_generalization/readme.md](domain_generalization/readme.md)
- Few-shot classification: [few_shot/readme.md](few_shot/readme.md)

---
# SiM + LFA

[`sim_lfa/`](sim_lfa/README.md) provides the SiM baseline and its LFA variants,
including feature caching, support sampling, training, checkpoint resumption,
evaluation, and result summaries.

- `--variant sim`: the frozen final-layer SiM baseline.
- `--variant full`, `last`, or `text_last`: Full LFA, Both-last-only, or Text-last-only.
- `--refit both`: report both the jointly trained classifier and the final ridge refit.
- `--refit none`: report only the jointly trained classifier.

Final refitting is an optional extension, **not a step of the
original SiM recipe**. The underlying CLIP backbone is frozen throughout.
See the [installation and reproducible commands](sim_lfa/README.md) and
[verification record](docs/provenance/sim_verification.json).

---
# ProLIP and CLIP-SVD experiments

The [experiment guide](reproductions/README.md) provides
ProLIP / ProLIP+LFA and CLIP-SVD / CLIP-SVD+LFA code, common support lists,
training settings, and results. ProLIP initializes LFA from a learned
visual projection; CLIP-SVD supplies frozen adapted encoder layers to LFA.
Full and Text-last-only variants are included for both.

---
# Acknowledgement
This code builds on [CLIP](https://github.com/openai/CLIP), [DomainBed](https://github.com/facebookresearch/DomainBed), [DPLCLIP](https://github.com/shogi880/DPLCLIP), [CoOp/Dassl](https://github.com/KaiyangZhou/CoOp), and [MaPLe](https://github.com/muzairkhattak/multimodal-prompt-learning).

See the [source and license notices](docs/SOURCES.md#third-party-code) for the
components included in the repository.

# Implementation and dependencies

## LFA

The few-shot LFA implementation is in `few_shot/trainers/lfa.py`. It aggregates
frozen CLIP layer features using trainable attention and value projections.
Dataset preparation and training commands are documented in the root README.

## SiM + LFA

`sim_lfa/` provides the SiM baseline and Full, Both-last-only, and Text-last-only
LFA variants. The source vocabulary contains 1,000 ImageNet class names from
[SiM](https://github.com/MaxZanella/vocabulary-free-FSL), commit
`46b253fd8c110689948e201b4ef8590d201df1d9`.

LFA and the target classifier are jointly trained. Optional final ridge
refitting is reported separately from the jointly trained classifier; it is
not a step of the original SiM recipe. See the [protocol and commands](../sim_lfa/README.md).

## ProLIP and CLIP-SVD

`reproductions/` provides the baseline and LFA integration experiments:

- ProLIP initializes LFA's image value projection from its learned projector;
  LFA then updates that copy along with its other attention/value matrices.
- CLIP-SVD supplies layer features from its frozen adapted encoders to LFA.
- Full and Text-last-only variants share support sets and training settings.

See the [experiment guide](../reproductions/README.md) for configurations,
dependencies, checkpoint handling, and result summaries.

## Third-party code

The notices below apply to the upstream material included in this repository.

| Upstream project | Material included | License notice |
| --- | --- | --- |
| [DomainBed](https://github.com/facebookresearch/DomainBed) and [DPLCLIP](https://github.com/shogi880/DPLCLIP) | Domain generalization framework and baseline code | [MIT](../domain_generalization/LICENCE) |
| [Big Transfer](https://github.com/google-research/big_transfer) | [DomainBed's Big Transfer module](../domain_generalization/domainbed/lib/big_transfer.py) | [Apache 2.0](../domain_generalization/licenses/Apache-2.0.txt) |
| [CoOp](https://github.com/KaiyangZhou/CoOp) | Few-shot training, datasets, and configurations | [MIT](../few_shot/LICENCE) |
| [MaPLe](https://github.com/muzairkhattak/multimodal-prompt-learning) | MaPLe trainer and prompt-learning extensions to CLIP | [MIT](../few_shot/licenses/MaPLe-MIT.txt) |
| [OpenAI CLIP](https://github.com/openai/CLIP) | CLIP model code, tokenizer and prompt templates in `few_shot/` and CLIP-derived code in CLIP-SVD | [MIT](../few_shot/clip/LICENSE) |
| [CLIP-SVD](https://github.com/HealthX-Lab/CLIP-SVD) | Source and configurations in `reproductions/third_party/CLIP-SVD/` | [MIT](../reproductions/third_party/CLIP-SVD/LICENSE) |
| [Dassl.pytorch](https://github.com/KaiyangZhou/Dassl.pytorch) | Training framework in `reproductions/third_party/Dassl.pytorch/` | [MIT](../reproductions/third_party/Dassl.pytorch/LICENSE) |
| [SiM](https://github.com/MaxZanella/vocabulary-free-FSL) | Class-name vocabulary in `sim_lfa/` | [Upstream AGPL 3.0 notice](../sim_lfa/licenses/SiM-AGPL-3.0.txt) |

The [ProLIP runners](../reproductions/README.md#prolip-then-prolip--lfa) and
[CLIP-Adapter runners](../experiments/table2/README.md) fetch their respective
upstream implementations at pinned Git revisions on first use.

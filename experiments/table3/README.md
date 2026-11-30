# Pattern Recognition 2026 Table 3

Measure adaptation cost on PACS and DomainNet using CLIP ViT-B/16. The benchmark runs dual-projection tuning (DP) and LFA with and without cached image features, and DPLCLIP and QLoRA without caching.

## Environment

Use Python 3.10, Git, curl, and a single NVIDIA GPU. The CUDA 12.8 dependencies are pinned in [requirements.txt](requirements.txt). The existing measurements used PyTorch 2.8.0, CUDA 12.8, and one A100 80 GB PCIe with NVIDIA driver 580.95.05.

Run from the repository root.

```bash
python3.10 -m venv work/envs/domainbed
export LFA_PYTHON="$PWD/work/envs/domainbed/bin/python"
"$LFA_PYTHON" -m pip --cache-dir work/cache/pip install \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  -r experiments/table3/requirements.txt
export CUDA_VISIBLE_DEVICES=0
```

## Prepare the inputs

```bash
bash experiments/table3/run.sh prepare
```

By default preparation writes to `work/table3/assets`. Set `LFA_EFFICIENCY_ASSETS_DIR` to reuse an existing workspace with this layout.

```text
assets/
  data/PACS/<domain>/<class>/<image>
  data/domain_net/<domain>/<class>/<image>
  weights/ViT-B-16.pt
  weights/hf-vit-b16/
```

The preparation script uses the PACS `kfold` archive and the six official DomainNet domain archives. It removes the images in DomainBed's duplicate manifest and logs preparation to `prepare.log`. The benchmark checks for 9,991 PACS and 586,575 DomainNet images and stores a hash of the ordered relative image paths and labels. The OpenAI and Hugging Face ViT-B/16 weights are checked against the SHA-256 values in [assets.py](assets.py). Obtain datasets and weights from their original releases under their terms.

## Run and render the table

```bash
bash experiments/table3/run.sh run
bash experiments/table3/run.sh summarize
```

[config.yaml](config.yaml) specifies seeds 0, 1 and 2, a batch size of 32 per source domain, the first domain held out, and 300 training steps. Each seed controls the 80/20 source split and the sampled mini-batches. The first target domains are PACS `art_painting` and DomainNet `clipart`. These seed and split choices are recorded for this reproduction.

For one condition, append `--datasets PACS --methods LFA_cached --seeds 0` to the run command. Use a separate `LFA_EFFICIENCY_WORK_DIR` for a different protocol. Run the same command again to continue interrupted work. Completed runs and their image features are reused. Three repetitions retain about 66 GiB of feature files.

Each run saves its log, losses, source hashes, Git commit, dependency and device information, data fingerprint, and measurements under `work/table3/runs/`. Summarization writes `table3.md` and `table3.csv`. The CSV records run counts and sample standard deviations. This fixed-workload benchmark reports training cost and does not save fitted models.

## Measurement boundaries

- DP stores the final-layer CLS features after layer normalization. LFA stores the CLS features from all 12 layers. Extraction runs separately for each cached method and repetition using the deterministic CLIP evaluation transform.
- Cached training reads these features and releases the frozen backbone before measuring peak allocated memory. The default retains LFA's intermediate text buffers. Retaining these tensors reproduced the reported peak on PACS and DomainNet in a controlled comparison. Set `retain_lfa_text_buffers: false` in a separate config to measure memory after clearing them.
- Uncached training runs on decoded images. DPLCLIP and QLoRA use the DomainBed implementations. CLIP uses FP32 with TF32 disabled. QLoRA uses 4-bit NF4, BF16 compute, and rank-4 attention adapters.
- CUDA is synchronized at the start and end of training. The peak memory is `torch.cuda.max_memory_allocated()` over that interval. Training time excludes extraction, model initialization, and evaluation.

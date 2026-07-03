# BS-cRT for Long-Tailed Recognition

This repository contains PyTorch code for long-tailed image classification. The main method is **BS-cRT**: a simple two-stage classifier-retraining procedure that starts from a Balanced Softmax model, freezes the backbone, and retrains only the final cosine classifier with Balanced Softmax on balanced `P x K` batches.

The repository also includes the original **CBRM** boundary-probe implementation as a diagnostic method. In our experiments, hardest-negative CBRM probes did not improve over the simpler BS-cRT recipe, so BS-cRT is the recommended method to use.

## What BS-cRT Does

BS-cRT separates representation learning from classifier balancing:

1. **Stage 1:** train a backbone and cosine classifier with Balanced Softmax on the original long-tailed training set.
2. **Stage 2:** freeze the backbone, initialize the classifier from Stage 1, and retrain only the classifier under balanced class exposure.
3. **Inference:** use the raw cosine logits, without adding the Balanced Softmax log-prior term.

The stage-2 loss still uses the empirical long-tailed prior inside Balanced Softmax. The balanced sampler changes which classes are exposed to the classifier during retraining; it does not replace the loss prior with a uniform prior.

This makes BS-cRT cheap to run and easy to deploy: it updates only the final classifier and does not change inference architecture, memory, or latency.

## Repository Layout

```text
configs/      Hydra configs for datasets, models, losses, and training stages
src/          Data loaders, samplers, models, losses, training engine, metrics
scripts/      Training, evaluation, experiment-launch, and result-summary utilities
tests/        Unit tests and smoke tests
outputs/      Local experiment outputs, ignored by git
data/         Local datasets, ignored by git
```


## Installation

Prerequisites: Python >= 3.10, Conda, PyTorch with CUDA support for GPU training.

```bash
conda create -n cbrm python=3.11 -y
conda activate cbrm
pip install -r requirements.txt
pip install -e .
```

The helper script performs the same setup:

```bash
bash scripts/setup.sh
```

## Data Preparation

### CIFAR-10-LT and CIFAR-100-LT

The CIFAR datasets are downloaded through `torchvision`. Generate long-tailed splits with:

```bash
conda run -n cbrm python scripts/make_cifar_lt.py \
  --dataset cifar100 --imbalance_factors 10 50 100 200

conda run -n cbrm python scripts/make_cifar_lt.py \
  --dataset cifar10 --imbalance_factors 50 100 200
```

Generated datasets are stored under `data/` and are ignored by git.

### ImageNet-LT, Places-LT, and iNaturalist

Dataset loaders and configs are included for ImageNet-LT, Places-LT, and iNaturalist-style long-tailed recognition. Put images and split files under `data/` according to the paths in `configs/dataset/*.yaml`. For ImageNet-LT and Places-LT, use the standard long-tailed split files and update the corresponding YAML paths if your local directory layout differs.

## Running BS-cRT

The cleanest workflow is to train Stage 1 explicitly, then pass its checkpoint to Stage 2.

### 1. Train the Balanced Softmax Stage-1 model

```bash
conda run -n cbrm python scripts/train_stage1.py \
  experiment=cifar100lt_bs_if100 \
  seed=1 \
  output_dir=outputs/cifar100lt_if100_bs_s1_seed1 \
  logging.comet.enabled=false
```

This writes checkpoints and metrics under `outputs/cifar100lt_if100_bs_s1_seed1/`. The trainer saves `best.pt` for monitoring and periodic `epoch_*.pt` checkpoints. If you want a fixed-schedule protocol, use the final epoch checkpoint, for example `epoch_199.pt` for the default 200-epoch Stage 1 schedule.

### 2. Run BS-cRT Stage 2

BS-cRT uses the stage-2 training script with CBRM components disabled and the backbone frozen:

```bash
conda run -n cbrm python scripts/train_stage2.py \
  experiment=cifar100lt_cbrm_bs_if100_stage2 \
  seed=1 \
  stage1_checkpoint=outputs/cifar100lt_if100_bs_s1_seed1/epoch_199.pt \
  cbrm.enabled=false \
  train.freeze_backbone=true \
  train.unfreeze_last_block=false \
  output_dir=outputs/cifar100lt_if100_bscrt_seed1 \
  logging.comet.enabled=false
```

For fixed-schedule reporting, use the final Stage-2 checkpoint, for example `epoch_39.pt` for the default 40-epoch schedule. The trainer also writes `final_eval/metrics.json` at the end of training.

### What the BS-cRT Overrides Mean

- `cbrm.enabled=false` disables boundary probes, prototype memory, and CBRM auxiliary terms.
- `train.freeze_backbone=true` freezes the full backbone.
- `train.unfreeze_last_block=false` keeps all backbone blocks frozen.
- The trainable parameters are only the final cosine classifier.
- Stage 2 uses `train.sampler=episodic_pk` with `P=16`, `K=8` by default.
- If a selected class has fewer than `K` examples, the sampler draws with replacement.

## Running Baselines

### End-to-end Balanced Softmax

```bash
conda run -n cbrm python scripts/train_stage1.py \
  experiment=cifar100lt_bs_if100 seed=1 logging.comet.enabled=false
```

### Classical cRT

```bash
conda run -n cbrm python scripts/train_stage1.py \
  experiment=cifar100lt_crt_if100_stage1 seed=1 logging.comet.enabled=false

conda run -n cbrm python scripts/train_stage2.py \
  experiment=cifar100lt_crt_if100_stage2 seed=1 logging.comet.enabled=false
```

### CE, Focal, and LDAM-DRW

```bash
conda run -n cbrm python scripts/train_stage1.py experiment=cifar100lt_ce_if100 seed=1
conda run -n cbrm python scripts/train_stage1.py experiment=cifar100lt_focal_if100 seed=1
conda run -n cbrm python scripts/train_stage1.py experiment=cifar100lt_ldam_if100 seed=1
```

## Optional CBRM Diagnostics

CBRM is kept for diagnostic experiments on synthetic boundary probes. A standard CBRM stage-2 run is:

```bash
conda run -n cbrm python scripts/train_stage2.py \
  experiment=cifar100lt_cbrm_bs_if100_stage2 \
  seed=1 \
  logging.comet.enabled=false
```

Useful overrides:

```bash
# Random-negative probes
conda run -n cbrm python scripts/train_stage2.py \
  experiment=cifar100lt_cbrm_bs_if100_stage2 \
  seed=1 \
  cbrm.negative_strategy=random \
  logging.comet.enabled=false

# Frozen-backbone CBRM probe diagnostic
conda run -n cbrm python scripts/train_stage2.py \
  experiment=cifar100lt_cbrm_bs_if100_stage2 \
  seed=1 \
  train.freeze_backbone=true \
  train.unfreeze_last_block=false \
  logging.comet.enabled=false
```

For last-block finetuning CBRM variants, the classifier and the final residual block are trainable; earlier backbone blocks remain frozen.

## Results and Summaries

Each run directory contains the resolved config, logs, checkpoints, metrics, and final evaluation outputs. The most useful files are:

```text
outputs/<run>/config.yaml
outputs/<run>/training_log.csv
outputs/<run>/final_eval/metrics.json
outputs/<run>/final_eval/per_class_metrics.csv
```

To aggregate local runs:

```bash
conda run -n cbrm python scripts/summarize_results.py --root outputs
```

If you use the optional indexing/reporting utilities, they read local `outputs/` directories and write aggregate tables under `outputs/tables/`. Generated outputs are ignored by git.

## Reproducibility Notes

- Seeds are passed through Hydra as `seed=<int>` and applied to `torch`, `numpy`, `random`, and CUDA where possible.
- Resolved configs are saved in every run directory.
- Checkpoints include optimizer and scheduler state.
- Comet logging is optional. Disable it with `logging.comet.enabled=false`.
- The default Stage-2 BS-cRT schedule uses 40 epochs, SGD, learning rate `0.01`, momentum `0.9`, weight decay `5e-4`, cosine decay, and episodic `P x K` sampling.

## Tests

```bash
pytest tests
```

For a quick smoke test:

```bash
bash tests/smoke_test.sh
```

## Citation

If you use this code, please cite the following manuscript:

```bibtex
@misc{bscrt2026,
  title  = {A Strong Balanced-Softmax Classifier-Retraining Baseline for Long-Tailed Recognition},
  author = {Anonymous},
  year   = {2026},
  note   = {Under review at Applied Artificial Intelligence}
}
```

## License

License to be finalized before public release.

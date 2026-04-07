# CBRM: Counterfactual Boundary Risk Minimization

A complete, reproducible PyTorch research codebase for **long-tailed image classification**, implementing the Counterfactual Boundary Risk Minimization (CBRM) method alongside standard baselines.

## Overview

Long-tailed distributions cause classifiers to over-fit head classes and under-perform on rare (tail) classes. CBRM addresses this by explicitly probing and hardening the *decision boundaries* between head and tail classes during a second-stage finetuning phase.

### Method Summary

CBRM is a **two-stage** approach:

**Stage 1 — Representation Learning:** Train a backbone + classifier using standard training (CE, Balanced Softmax, etc.) with instance-balanced sampling. Optionally include a supervised contrastive branch.

**Stage 2 — Boundary-Risk Finetuning:** Fine-tune the last residual block and classifier using class-balanced episodic batches with the CBRM objective:

1. **Multi-prototype class representation:** Each class $c$ maintains $M$ prototypes $\mu_{c,m}$ updated via EMA.
2. **Hard negative selection:** For each sample $z_i$, find the hardest negative class $j_i = \arg\max_{k \neq y_i} \text{logit}_k$.
3. **Boundary probe bisection:** Search along $p(t) = \text{normalize}(z_i + t \cdot d_i)$ where $d_i = \text{normalize}(\mu_{\text{neg}} - \mu_{\text{pos}})$ to find $t^*$ where $\text{logit}_{y_i}(p(t^*)) \approx \text{logit}_{j_i}(p(t^*))$.
4. **Tangent thickening:** Perturb probes orthogonally: $b_i = \text{normalize}(p(t^*) + \sigma \cdot \xi_\perp)$.
5. **Margin violation:** $v_i = \text{softplus}(\gamma_i - (\text{logit}_{y_i}(b_i) - \text{logit}_{j_i}(b_i)))$.
6. **Class-balanced risk:** Average violations per class, optionally using top-$k$ (CVaR).

Total Stage-2 loss:

$$L = L_{\text{anchor}} + \lambda_{\text{cbr}} L_{\text{cbr}} + \lambda_{\text{compact}} L_{\text{compact}} + \lambda_{\text{sep}} L_{\text{sep}}$$

## Installation

### Prerequisites
- NVIDIA GPU(s) with CUDA support
- Conda with the `cbrm` environment (PyTorch ≥ 2.0, torchvision, comet-ml)

### Setup
```bash
# Clone and setup
cd ~/dev/cbrm
bash scripts/setup.sh
```

This will:
- Install all Python dependencies into the `cbrm` conda env
- Create `data/`, `outputs/`, `logs/` directories
- Install the `cbrm` package in editable mode

### Manual dependency install (if needed)
```bash
conda activate cbrm
pip install -r requirements.txt
pip install -e .
```

## Dataset Preparation

### CIFAR-10-LT / CIFAR-100-LT
Auto-downloaded from torchvision. Generate long-tail splits:
```bash
conda run -n cbrm python scripts/make_cifar_lt.py --dataset cifar100 --imbalance_factors 10 50 100 200
conda run -n cbrm python scripts/make_cifar_lt.py --dataset cifar10 --imbalance_factors 50 100 200
```

### ImageNet-LT
1. Download ImageNet ILSVRC2012 (train + val)
2. Download split files from [OLTR](https://github.com/zhmiao/OpenLongTailRecognition-OLTR)
3. Place in:
```
data/ImageNet_LT/
    train/          # ImageFolder format
    val/
    ImageNet_LT_train.txt
    ImageNet_LT_test.txt
```

### Places-LT
1. Download Places365 dataset
2. Download split files from [OLTR](https://github.com/zhmiao/OpenLongTailRecognition-OLTR)
3. Place in:
```
data/Places_LT/
    train/
    val/
    Places_LT_train.txt
    Places_LT_test.txt
```

### iNaturalist 2018
1. Download from [iNat Competition](https://github.com/visipedia/inat_comp/tree/master/2018)
2. Place in:
```
data/iNaturalist/
    train_val2018/
    train2018.json
    val2018.json
```

## Training

### Single-Stage Baselines
```bash
# Cross-Entropy
conda run -n cbrm python scripts/train_stage1.py experiment=cifar100lt_ce_if100 seed=1

# Focal Loss
conda run -n cbrm python scripts/train_stage1.py experiment=cifar100lt_focal_if100 seed=1

# LDAM-DRW
conda run -n cbrm python scripts/train_stage1.py experiment=cifar100lt_ldam_if100 seed=1

# Balanced Softmax
conda run -n cbrm python scripts/train_stage1.py experiment=cifar100lt_bs_if100 seed=1
```

### cRT (Classifier Retraining)
```bash
# Stage 1: representation learning
conda run -n cbrm python scripts/train_stage1.py experiment=cifar100lt_crt_if100_stage1 seed=1

# Stage 2: freeze backbone, retrain classifier
conda run -n cbrm python scripts/train_stage2.py experiment=cifar100lt_crt_if100_stage2 seed=1
```

### CBRM-BS
```bash
# Stage 1: train with Balanced Softmax
conda run -n cbrm python scripts/train_stage1.py experiment=cifar100lt_cbrm_bs_if100_stage1 seed=1

# Stage 2: boundary-risk finetuning
conda run -n cbrm python scripts/train_stage2.py experiment=cifar100lt_cbrm_bs_if100_stage2 seed=1
```

### Custom hyperparameters (Hydra overrides)
```bash
# Change imbalance factor
conda run -n cbrm python scripts/train_stage1.py experiment=cifar100lt_bs_if100 dataset.imbalance_factor=200

# Change CBRM parameters
conda run -n cbrm python scripts/train_stage2.py experiment=cifar100lt_cbrm_bs_if100_stage2 \
    cbrm.num_prototypes=4 cbrm.lambda_cbr=2.0 cbrm.alpha=0.5

# Enable SupCon branch
conda run -n cbrm python scripts/train_stage1.py experiment=cifar100lt_bs_if100 supcon.enabled=true
```

## Experiment Suites

### Launch a full suite across 4 GPUs
```bash
# Main CIFAR-100-LT experiments (6 methods × 3 IFs × 3 seeds = 54+ runs)
bash scripts/run_suite.sh cifar100lt_main

# Ablations on CIFAR-100-LT IF=100
bash scripts/run_suite.sh cifar100lt_ablations

# Quick smoke test (2 epochs)
bash scripts/run_suite.sh smoke_test
```

### Monitor experiments
```bash
# Check status
bash scripts/status.sh

# Attach to tmux
bash scripts/attach_tmux.sh cbrm_suite

# Kill a suite
bash scripts/kill_suite.sh cbrm_suite
```

### Summarize results
```bash
conda run -n cbrm python scripts/summarize_results.py --input outputs/ --output outputs/summary
conda run -n cbrm python scripts/plot_results.py --input outputs/summary/aggregated_results.csv
```

## Multi-GPU Strategy

This codebase is designed for **4× GTX 1080 Ti** (11 GB VRAM each).

### Concurrent single-GPU runs (default for CIFAR)
Run 4 experiments simultaneously, one per GPU. This is the default strategy and is usually faster for many small runs:
```
GPU 0: CE seed 1
GPU 1: Balanced Softmax seed 1
GPU 2: cRT stage 1 seed 1
GPU 3: CBRM-BS seed 1
```

The experiment scheduler (`scripts/run_experiments.py`) manages this automatically.

### DDP for single large runs
For ImageNet-scale or when you want to train one model across all GPUs:
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 scripts/train_stage1.py \
    experiment=cifar100lt_bs_if100 seed=1
```

Or using the launch scripts:
```bash
bash scripts/launch_stage1.sh --config cifar100lt_bs_if100 --seed 1 --ddp 0,1,2,3
```

## tmux Supervision Workflow

```bash
# Launch suite
bash scripts/run_suite.sh cifar100lt_main

# List sessions
tmux ls

# Attach to suite
tmux attach -t cbrm_suite

# Navigate windows (Ctrl-b n = next, Ctrl-b p = previous, Ctrl-b w = list)

# Detach (keep running): Ctrl-b d

# Kill everything
bash scripts/kill_suite.sh cbrm_suite
```

## Comet ML Setup

CBRM integrates with [Comet ML](https://www.comet.com/) for experiment tracking.

### Configuration
Credentials are read from `~/.comet.config`:
```ini
[comet]
api_key=YOUR_API_KEY
workspace=YOUR_WORKSPACE
```

Config options (in YAML):
```yaml
logging:
  comet:
    enabled: true
    project_name: long-tail-experiments
    workspace: null  # reads from ~/.comet.config
    experiment_name: null  # auto-generated
    tags: []
```

### Disable Comet
```bash
conda run -n cbrm python scripts/train_stage1.py ... logging.comet.enabled=false
```

### Logged data
- Hyperparameters
- Training loss / validation metrics per epoch
- Final test metrics
- Confusion matrices
- Output directory and git commit hash
- Experiment name, method, dataset, IF, seed

## Evaluation

### Standalone evaluation
```bash
conda run -n cbrm python scripts/eval.py --checkpoint outputs/cifar100_bs_if100_seed1/best.pt
```

### Metrics computed
| Metric | Description |
|--------|-------------|
| Top-1 Accuracy | Overall accuracy |
| Balanced Accuracy | Mean of per-class accuracies |
| Many/Medium/Few Accuracy | Accuracy by frequency bucket |
| Macro-F1 | Macro-averaged F1 score |
| Worst-Class Accuracy | Minimum per-class accuracy |
| ECE | Expected Calibration Error |
| Head→Tail / Tail→Head | Cross-bucket confusion rates |
| Margin statistics | Logit margin by frequency bucket |

### Outputs per run
- `metrics.json` — all metric values
- `per_class_metrics.csv` — per-class accuracy and train counts
- `confusion_matrix.png` — normalized confusion matrix
- `reliability_diagram.png` — calibration curve
- `margin_histogram.png` — margin distribution by frequency bucket
- `training_log.csv` — epoch-by-epoch training log

## Ablations

Run on CIFAR-100-LT IF=100 (included in `cifar100lt_ablations` suite):

| Ablation | Config override |
|----------|----------------|
| Mean risk (vs top-k) | `cbrm.alpha=null` |
| M=1 prototype | `cbrm.num_prototypes=1` |
| M=4 prototypes | `cbrm.num_prototypes=4` |
| No counterfactual probes | `cbrm.lambda_cbr=0.0` |
| Random negative | `cbrm.negative_strategy=random` |
| No tangent thickening | `cbrm.use_tangent_thickening=false` |
| Full backbone freeze | `train.freeze_backbone=true train.unfreeze_last_block=false` |
| Fixed margin | `cbrm.margin_type=fixed` |
| Freq-adaptive margin | `cbrm.margin_type=frequency_adaptive` |

## Testing

```bash
# Run all tests
conda run -n cbrm python -m pytest tests/ -v

# Run specific test
conda run -n cbrm python -m pytest tests/test_losses.py -v

# Smoke test (2-epoch full pipeline)
bash tests/smoke_test.sh
```

## Reproducibility

- All experiments use deterministic seeding (`torch`, `numpy`, `random`, CUDA)
- Config snapshots are saved with every run
- Git commit hash is logged
- Class counts and split metadata are saved
- Checkpoints include full optimizer/scheduler state for exact resume

## Expected Runtimes (4× GTX 1080 Ti)

| Task | Approximate time |
|------|-----------------|
| CIFAR-100-LT Stage 1 (200 epochs) | ~1.5 hours |
| CIFAR-100-LT Stage 2 CBRM (40 epochs) | ~20 minutes |
| Full CIFAR-100-LT main suite (54 runs) | ~12-15 hours |
| CIFAR-100-LT ablations (12 runs) | ~4 hours |
| Smoke test | ~5 minutes |

## Repository Structure

```
cbrm/
├── README.md
├── requirements.txt
├── setup.py
├── configs/
│   ├── config.yaml              # Top-level Hydra config
│   ├── dataset/                 # Dataset configs
│   ├── model/                   # Model configs
│   ├── loss/                    # Loss configs
│   ├── train/                   # Training configs (stage1, stage2_cbrm, stage2_crt)
│   ├── logging/                 # Logging configs (Comet)
│   └── experiment/              # Experiment presets
├── src/
│   ├── data/
│   │   ├── cifar_lt.py          # CIFAR-10/100-LT generation
│   │   ├── imagenet_lt.py       # ImageNet-LT loader
│   │   ├── places_lt.py         # Places-LT loader
│   │   ├── inat.py              # iNaturalist loader
│   │   ├── transforms.py        # Augmentations (CIFAR, ImageNet, SupCon)
│   │   ├── samplers.py          # Instance, class-balanced, P×K episodic
│   │   └── datasets.py          # Factory functions
│   ├── models/
│   │   ├── backbones.py         # ResNet-32 (CIFAR), ResNet-50
│   │   ├── classifier.py        # NormLinear (cosine), Linear
│   │   ├── projection_head.py   # MLP for SupCon
│   │   └── prototypes.py        # Multi-prototype EMA memory
│   ├── losses/
│   │   ├── ce.py                # Cross-Entropy
│   │   ├── focal.py             # Focal Loss
│   │   ├── ldam.py              # LDAM-DRW
│   │   ├── balanced_softmax.py  # Balanced Softmax
│   │   ├── supcon.py            # Supervised Contrastive
│   │   ├── cbrm.py              # CBRM (boundary probes, bisection, thickening)
│   │   └── regularizers.py      # Compactness + separation
│   ├── engine/
│   │   ├── trainer.py           # Unified training loop
│   │   ├── evaluator.py         # Evaluation with all metrics
│   │   ├── metrics.py           # Metric computations
│   │   ├── checkpoint.py        # Save/load
│   │   ├── comet_logger.py      # Comet ML wrapper
│   │   ├── hooks.py             # LR schedule, DRW, CBRM warmup
│   │   └── distributed.py       # DDP helpers
│   └── utils/
│       ├── seed.py              # Deterministic seeding
│       ├── dist.py              # Rank/world helpers
│       ├── logging.py           # Console, CSV, JSON loggers
│       ├── config.py            # Hydra helpers
│       ├── plotting.py          # Confusion, reliability, histograms
│       └── misc.py              # AMP, freeze, timers
├── scripts/
│   ├── train_stage1.py          # Stage 1 entry point
│   ├── train_stage2.py          # Stage 2 entry point
│   ├── eval.py                  # Standalone evaluation
│   ├── make_cifar_lt.py         # Generate CIFAR-LT splits
│   ├── run_experiments.py       # GPU scheduler
│   ├── summarize_results.py     # Aggregate results
│   ├── plot_results.py          # Comparison plots
│   ├── setup.sh                 # Environment setup
│   ├── launch_stage1.sh         # tmux launcher for stage 1
│   ├── launch_stage2.sh         # tmux launcher for stage 2
│   ├── run_suite.sh             # Full suite launcher
│   ├── attach_tmux.sh           # tmux attach helper
│   ├── status.sh                # Status dashboard
│   └── kill_suite.sh            # Kill experiment suite
├── tests/
│   ├── test_losses.py
│   ├── test_samplers.py
│   ├── test_prototypes.py
│   ├── test_boundary_probe.py
│   ├── test_metrics.py
│   ├── test_remote_scripts.py
│   └── smoke_test.sh
├── data/                        # Datasets (gitignored)
├── outputs/                     # Experiment outputs (gitignored)
└── logs/                        # Training logs (gitignored)
```

## Default Hyperparameters

### Stage 1
| Parameter | Value |
|-----------|-------|
| Epochs | 200 |
| Optimizer | SGD (momentum=0.9) |
| Learning rate | 0.1 |
| Weight decay | 5e-4 |
| Scheduler | Cosine annealing |
| Batch size | 128 |

### Stage 2 (CBRM)
| Parameter | Value |
|-----------|-------|
| Epochs | 40 |
| Optimizer | SGD (momentum=0.9) |
| Learning rate | 0.01 |
| Sampler | Episodic P=16, K=8 |
| Warmup epochs | 3 |
| Prototypes (M) | 2 |
| λ_cbr | 1.0 |
| λ_compact | 0.05 |
| λ_sep | 0.01 |
| Top-k α | 0.25 |
| γ₀ | 0.2 |
| ρ | 0.05 |
| σ₀ | 0.02 |
| Bisection steps | 5 |
| t_max | 0.8 |

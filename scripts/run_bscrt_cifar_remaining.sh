#!/bin/bash
# Run BS-cRT on CIFAR-100-LT (IF=50, IF=200) and CIFAR-10-LT (IF=50, IF=200), 3 seeds each.
# 4 batches of 3 runs each (1 GPU per run). Sequential between batches.
set -u
cd "$(dirname "$0")/.."

launch() {
  local gpu=$1; local exp=$2; local seed=$3; local outdir=$4
  CUDA_VISIBLE_DEVICES=$gpu nohup conda run -n cbrm --no-capture-output \
    python scripts/train_stage2.py \
      experiment=$exp seed=$seed \
      cbrm.lambda_cbr=0.0 \
      train.freeze_backbone=true train.unfreeze_last_block=false \
      output_dir=$outdir \
    > /tmp/$(basename $outdir).log 2>&1 &
}

date

echo "==== batch 1: CIFAR-100 IF=50  ===="
for s in 1 2 3; do launch $((s-1)) cifar100lt_cbrm_bs_if50_stage2  $s outputs/bscrt_cifar100_if50_seed$s;  done
wait
echo "==== batch 1 done at $(date) ===="

echo "==== batch 2: CIFAR-100 IF=200 ===="
for s in 1 2 3; do launch $((s-1)) cifar100lt_cbrm_bs_if200_stage2 $s outputs/bscrt_cifar100_if200_seed$s; done
wait
echo "==== batch 2 done at $(date) ===="

echo "==== batch 3: CIFAR-10  IF=50  ===="
for s in 1 2 3; do launch $((s-1)) cifar10lt_cbrm_bs_if50_stage2   $s outputs/bscrt_cifar10_if50_seed$s;   done
wait
echo "==== batch 3 done at $(date) ===="

echo "==== batch 4: CIFAR-10  IF=200 ===="
for s in 1 2 3; do launch $((s-1)) cifar10lt_cbrm_bs_if200_stage2  $s outputs/bscrt_cifar10_if200_seed$s;  done
wait
echo "==== batch 4 done at $(date) ===="

echo "ALL DONE at $(date)"

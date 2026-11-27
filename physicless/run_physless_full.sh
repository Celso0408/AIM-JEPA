#!/usr/bin/env bash
# Reduced-physics ablation, FULL (seed 7), paired with ../outputs/true_jepa_full_0b451b27_da810011.
# Same environment and batch settings as the paired FULL run (microbatch and evaluation batch 1, effective batch 16).
# Set PYTHON to the interpreter of the project environment (default: python).
cd "$(dirname "$0")"
export PSI_JEPA_CPU_WORKERS=24 PSI_JEPA_DATALOADER_WORKERS=8
export PSI_JEPA_TRAINING_MICROBATCH_SIZE=1 PSI_JEPA_EVALUATION_BATCH_SIZE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
"${PYTHON:-python}" -u main.py --mode FULL --seed 7 >> run_physless_full.out 2>&1
echo "=== main.py exited with status $? at $(date -u) ===" >> run_physless_full.out

#!/bin/bash
# The benchmark as a Slurm array job, one GPU per task: task i runs every 24th model from
# model i. This is the job that made results/, on the accel partition of the Fox cluster
# (University of Oslo); change the account, partition and environment for another cluster.
#SBATCH --job-name=cp4kge-benchmark
#SBATCH --account=ec716
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-23%12
#SBATCH --output=%x-%A_%a.out
# Submit from the root of the repository, with a Python environment that has cp4kge:
#   sbatch benchmarks/slurm.sbatch
export OMP_NUM_THREADS=4
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
python benchmarks/run.py benchmarks/results --device cuda --task "$SLURM_ARRAY_TASK_ID" --tasks 24

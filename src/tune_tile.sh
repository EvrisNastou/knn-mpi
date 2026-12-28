#!/bin/bash -l
#SBATCH --job-name=tune_tile
#SBATCH --partition=rome
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.out

# Benchmark different tile sizes (-t) on Aristotle (rome) for part_1.
# Submit from knn-mpi/src with: sbatch tune_tile.sh

source /mnt/apps/share/pds-data/sw/env.sh
export MPIR_CVAR_ASYNC_PROGRESS=1

echo "Job $SLURM_JOB_ID on $SLURM_JOB_NODELIST"
echo "========================================"

TILES=(128 256 512 1024 2048 4096)

echo "--- Dataset: mnist.mat (n=70000, d=784) ---"
for T in "${TILES[@]}"; do
  echo ">>> Running tile = $T"
  srun ./part_1 /mnt/apps/share/pds-data/mnist.mat -t "$T"
done

# Optional: uncomment and put your AEM to also verify on personal (d=64)
# AEM=10000
# echo "--- Dataset: personal (n=524288, d=64) ---"
# for T in "${TILES[@]}"; do
#   echo ">>> Running tile = $T"
#   srun ./part_1 personal "$AEM" -t "$T"
# done

echo "========================================"
sacct -j "$SLURM_JOB_ID" -o JobID,NTasks,AllocCPUS,Elapsed,MaxRSS,State

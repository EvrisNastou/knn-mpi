#!/bin/bash -l
#SBATCH --job-name=00_tune_tile
#SBATCH --partition=rome
#SBATCH --nodes=2
#SBATCH --ntasks=16
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:15:00
#SBATCH --output=/home/e/epnastou/knn-mpi/results/exp_20261230_113318/00_tune_tile/slurm-%j.out

set -o pipefail
source "/mnt/apps/share/pds-data/sw/env.sh"
export UCX_TLS=tcp,sm,self
export UCX_NET_DEVICES=ens10f0np0
export MPIR_CVAR_ASYNC_PROGRESS=1

SRC_DIR="/home/e/epnastou/knn-mpi/src"
RESULTS_DIR="/home/e/epnastou/knn-mpi/results/exp_20261230_113318"
EXP_DIR="/home/e/epnastou/knn-mpi/results/exp_20261230_113318/00_tune_tile"
echo "job,step,data,part,p,thread,total,max_comp,max_wait,max_reduce,mode,tile" > "$EXP_DIR/times.csv"

echo "Job $SLURM_JOB_ID on $SLURM_JOB_NODELIST"

run_step() {
  local label="$1"
  shift
  local logfile="$EXP_DIR/${label}.log"
  echo "============================================================"
  echo "[$(date '+%H:%M:%S')] Running: $label"
  echo "  cmd: srun $*"
  echo "============================================================"
  if srun "$@" 2>&1 | tee "$logfile"; then
    grep '^CSV: ' "$logfile" | sed 's/^CSV: //' >> "$EXP_DIR/times.csv" || true
  else
    echo "WARNING: step '$label' exited with non-zero status" >&2
  fi
}

save_sacct() {
  sleep 2
  sacct -j "$SLURM_JOB_ID" -o JobID,JobName%28,NTasks,AllocCPUS,NodeList%20,Elapsed,MaxRSS,State \
    | tee "$EXP_DIR/sacct.txt"
}

read_best_tile() {
  local tile_file="$RESULTS_DIR/best_tile.txt"
  if [[ ! -s "$tile_file" ]]; then
    echo "ERROR: $tile_file not found or empty!" >&2
    exit 1
  fi
  BEST_TILE="$(tr -d '[:space:]' < "$tile_file")"
  if [[ ! "$BEST_TILE" =~ ^[0-9]+$ ]]; then
    echo "ERROR: invalid tile value '$BEST_TILE' in $tile_file" >&2
    exit 1
  fi
  echo "Using BEST_TILE=$BEST_TILE (from $tile_file)"
}

TILES=(128 256 512 1024 2048 4096)
for T in "${TILES[@]}"; do
  run_step "part_1_mnist_tile_${T}" "$SRC_DIR/part_1" "/mnt/apps/share/pds-data/mnist.mat" -t "$T"
done

# Select the tile with the minimum total time (column 7 = total, column 12 = tile)
BEST_TILE=$(awk -F',' '
  NR > 1 && $7 != "" && $12 != "" {
    t = $7 + 0
    if (!found || t < best_t) {
      best_t = t
      best_tile = $12
      found = 1
    }
  }
  END {
    if (found) print best_tile
  }
' "$EXP_DIR/times.csv")

if [[ -z "$BEST_TILE" || ! "$BEST_TILE" =~ ^[0-9]+$ ]]; then
  echo "ERROR: failed to determine best tile from $EXP_DIR/times.csv" >&2
  exit 1
fi

echo "$BEST_TILE" > "$RESULTS_DIR/best_tile.txt"
echo "============================================================"
echo "BEST TILE SELECTED: $BEST_TILE (saved to $RESULTS_DIR/best_tile.txt)"
echo "============================================================"

save_sacct

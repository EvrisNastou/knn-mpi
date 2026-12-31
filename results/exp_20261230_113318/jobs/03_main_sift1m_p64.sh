#!/bin/bash -l
#SBATCH --job-name=03_main_sift1m_p64
#SBATCH --partition=rome
#SBATCH --exclude=cn48
#SBATCH --nodes=2
#SBATCH --ntasks=64
#SBATCH --ntasks-per-node=32
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=01:15:00
#SBATCH --output=/home/e/epnastou/knn-mpi/results/exp_20261230_113318/03_main_sift1m_p64/slurm-%j.out

set -o pipefail
source "/mnt/apps/share/pds-data/sw/env.sh"
export UCX_TLS=tcp,sm,self
export UCX_NET_DEVICES=ens10f0np0,bond0
export MPIR_CVAR_ASYNC_PROGRESS=1

SRC_DIR="/home/e/epnastou/knn-mpi/src"
RESULTS_DIR="/home/e/epnastou/knn-mpi/results/exp_20261230_113318"
EXP_DIR="/home/e/epnastou/knn-mpi/results/exp_20261230_113318/03_main_sift1m_p64"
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
read_best_tile

for PART in 1 2 3; do
  run_step "part_${PART}_sift1m_overlap"    "$SRC_DIR/part_${PART}" /mnt/apps/share/pds-data/sift1m.mat -t "$BEST_TILE"
  run_step "part_${PART}_sift1m_no-overlap" "$SRC_DIR/part_${PART}" /mnt/apps/share/pds-data/sift1m.mat -t "$BEST_TILE" --no-overlap
  run_step "part_${PART}_sift1m_comm-only"  "$SRC_DIR/part_${PART}" /mnt/apps/share/pds-data/sift1m.mat -t "$BEST_TILE" --comm-only
done

save_sacct

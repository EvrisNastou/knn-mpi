#!/bin/bash
# run_experiments.sh -- Orchestrates all HW2 all-kNN benchmarks on Aristotle (Slurm).
#
# What it does:
#   1. Submits 00_tune_tile (part_1 on mnist, tile in {128..4096}) and saves
#      the fastest tile to <RESULTS_DIR>/best_tile.txt.
#   2. Submits all required experiments (README.md L265-L282) with
#      --dependency=afterok:<tune_job_id>, each reading best_tile.txt:
#        - 01_main_mnist_p64:          part_{1,2,3} x {overlap,no-overlap,comm-only}, p=64, 2 cores, thread=1
#        - 02_main_personal_p64:       part_{1,2,3} x {overlap,no-overlap,comm-only}, p=64, 2 cores, thread=1
#        - 03_main_sift1m_p64:         part_{1,2,3} x {overlap,no-overlap,comm-only}, p=64, 2 cores, thread=1
#        - 04_scaling_p8:              part_{1,2,3} on personal, p=8,  2 cores, thread=1
#        - 05_scaling_p16:             part_{1,2,3} on personal, p=16, 2 cores, thread=1
#        - 06_scaling_p32:             part_{1,2,3} on personal, p=32, 2 cores, thread=1
#        - 07_p1_128cores_p64_nothread:  part_1 on personal, p=64,  2 cores, thread=0, all 3 modes
#        - 08_p1_128cores_p128_nothread: part_1 on personal, p=128, 1 core,  thread=0, all 3 modes
#        - 09_variance_part3_p64:      part_3 on personal x 5 runs (saves knn-personal.mat on run 1)
#        - 10_gist1m_part3_p64:        part_3 on gist1m (once), p=64, 2 cores, thread=1
#   3. Creates <RESULTS_DIR>/collect_results.sh to merge all CSVs and sacct memory stats.
#
# Usage:
#   ./run_experiments.sh <AEM> [--skip-gist] [--dry-run] [--out-dir DIR]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DATA_DIR="/mnt/apps/share/pds-data"
ENV_SCRIPT="/mnt/apps/share/pds-data/sw/env.sh"

AEM=""
SKIP_GIST=0
DRY_RUN=0
RESULTS_DIR=""
NODES=2

usage() {
  cat <<EOF
Usage: $0 <AEM> [options]

Arguments:
  <AEM>           Your student ID number (used as seed for the personal dataset)

Options:
  --nodes N       Number of nodes to span per job (default: 2; use 0 to let Slurm decide)
  --skip-gist     Do not submit the gist1m job (useful for testing first)
  --dry-run       Generate all sbatch scripts and directories without calling sbatch
  --out-dir DIR   Custom results directory (default: knn-mpi/results/exp_<timestamp>)
  -h, --help      Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --nodes)     NODES="$2"; shift 2 ;;
    --skip-gist) SKIP_GIST=1; shift ;;
    --dry-run)   DRY_RUN=1; shift ;;
    --out-dir)   RESULTS_DIR="$2"; shift 2 ;;
    -h|--help)   usage; exit 0 ;;
    -*)          echo "Unknown option: $1" >&2; usage; exit 1 ;;
    *)
      if [[ -z "$AEM" ]]; then
        AEM="$1"; shift
      else
        echo "Unexpected argument: $1" >&2; usage; exit 1
      fi
      ;;
  esac
done

if [[ -z "$AEM" || ! "$AEM" =~ ^[0-9]+$ ]]; then
  echo "Error: please provide a numeric AEM." >&2
  usage
  exit 1
fi

if [[ ! "$NODES" =~ ^[0-9]+$ ]]; then
  echo "Error: --nodes must be a non-negative integer." >&2
  exit 1
fi

if [[ "$NODES" -gt 0 ]] && (( 8 % NODES != 0 )); then
  echo "Error: --nodes ($NODES) must divide 8 (so all p in {8,16,32,64,128} split evenly across nodes)." >&2
  exit 1
fi

# Helper to emit #SBATCH node placement lines for a given ntasks
node_sbatch_lines() {
  local ntasks="$1"
  if [[ "$NODES" -gt 0 ]]; then
    local per_node=$((ntasks / NODES))
    printf '#SBATCH --nodes=%d\n#SBATCH --ntasks=%d\n#SBATCH --ntasks-per-node=%d' "$NODES" "$ntasks" "$per_node"
  else
    printf '#SBATCH --ntasks=%d' "$ntasks"
  fi
}

# Verify binaries exist (skip check only if --dry-run)
if [[ "$DRY_RUN" -eq 0 ]]; then
  for bin in part_1 part_2 part_3; do
    if [[ ! -x "$SCRIPT_DIR/$bin" ]]; then
      echo "Error: $SCRIPT_DIR/$bin not found or not executable." >&2
      echo "Compile first on the login node:" >&2
      echo "  source $ENV_SCRIPT && cd $SCRIPT_DIR && make" >&2
      exit 1
    fi
  done
fi

if [[ -z "$RESULTS_DIR" ]]; then
  RESULTS_DIR="$REPO_ROOT/results/exp_$(date +%Y%m%d_%H%M%S)"
fi
JOBS_DIR="$RESULTS_DIR/jobs"
mkdir -p "$JOBS_DIR"

CSV_HEADER="job,step,data,part,p,thread,total,max_comp,max_wait,max_reduce,mode,tile"

# Common helper snippet embedded in every generated Slurm job script
read -r -d '' COMMON_HELPERS <<'EOF' || true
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
EOF

# ---------------------------------------------------------------------------
# 00_tune_tile: Find best tile on part_1 (mnist) and write best_tile.txt
# ---------------------------------------------------------------------------
mkdir -p "$RESULTS_DIR/00_tune_tile"
cat > "$JOBS_DIR/00_tune_tile.sh" <<EOF
#!/bin/bash -l
#SBATCH --job-name=00_tune_tile
#SBATCH --partition=rome
#SBATCH --exclude=cn48
$(node_sbatch_lines 16)
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:15:00
#SBATCH --output=$RESULTS_DIR/00_tune_tile/slurm-%j.out

set -o pipefail
source "$ENV_SCRIPT"
export UCX_TLS=tcp,sm,self
export UCX_NET_DEVICES=ens10f0np0,bond0
export MPIR_CVAR_ASYNC_PROGRESS=1

SRC_DIR="$SCRIPT_DIR"
RESULTS_DIR="$RESULTS_DIR"
EXP_DIR="$RESULTS_DIR/00_tune_tile"
echo "$CSV_HEADER" > "\$EXP_DIR/times.csv"

echo "Job \$SLURM_JOB_ID on \$SLURM_JOB_NODELIST"

$COMMON_HELPERS

TILES=(128 256 512 1024 2048 4096)
for T in "\${TILES[@]}"; do
  run_step "part_1_mnist_tile_\${T}" "\$SRC_DIR/part_1" "$DATA_DIR/mnist.mat" -t "\$T"
done

# Select the tile with the minimum total time (column 7 = total, column 12 = tile)
BEST_TILE=\$(awk -F',' '
  NR > 1 && \$7 != "" && \$12 != "" {
    t = \$7 + 0
    if (!found || t < best_t) {
      best_t = t
      best_tile = \$12
      found = 1
    }
  }
  END {
    if (found) print best_tile
  }
' "\$EXP_DIR/times.csv")

if [[ -z "\$BEST_TILE" || ! "\$BEST_TILE" =~ ^[0-9]+$ ]]; then
  echo "ERROR: failed to determine best tile from \$EXP_DIR/times.csv" >&2
  exit 1
fi

echo "\$BEST_TILE" > "\$RESULTS_DIR/best_tile.txt"
echo "============================================================"
echo "BEST TILE SELECTED: \$BEST_TILE (saved to \$RESULTS_DIR/best_tile.txt)"
echo "============================================================"

save_sacct
EOF

# ---------------------------------------------------------------------------
# Helper to generate a main 64x2 job (3 parts x 3 modes for one dataset)
# ---------------------------------------------------------------------------
write_main_dataset_job() {
  local job_name="$1"
  local data_label="$2"
  local data_args="$3"
  local walltime="$4"
  local exp_dir="$RESULTS_DIR/$job_name"
  mkdir -p "$exp_dir"

  cat > "$JOBS_DIR/${job_name}.sh" <<EOF
#!/bin/bash -l
#SBATCH --job-name=$job_name
#SBATCH --partition=rome
#SBATCH --exclude=cn48
$(node_sbatch_lines 64)
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=$walltime
#SBATCH --output=$exp_dir/slurm-%j.out

set -o pipefail
source "$ENV_SCRIPT"
export UCX_TLS=tcp,sm,self
export UCX_NET_DEVICES=ens10f0np0,bond0
export MPIR_CVAR_ASYNC_PROGRESS=1

SRC_DIR="$SCRIPT_DIR"
RESULTS_DIR="$RESULTS_DIR"
EXP_DIR="$exp_dir"
echo "$CSV_HEADER" > "\$EXP_DIR/times.csv"

echo "Job \$SLURM_JOB_ID on \$SLURM_JOB_NODELIST"

$COMMON_HELPERS
read_best_tile

for PART in 1 2 3; do
  run_step "part_\${PART}_${data_label}_overlap"    "\$SRC_DIR/part_\${PART}" $data_args -t "\$BEST_TILE"
  run_step "part_\${PART}_${data_label}_no-overlap" "\$SRC_DIR/part_\${PART}" $data_args -t "\$BEST_TILE" --no-overlap
  run_step "part_\${PART}_${data_label}_comm-only"  "\$SRC_DIR/part_\${PART}" $data_args -t "\$BEST_TILE" --comm-only
done

save_sacct
EOF
}

write_main_dataset_job "01_main_mnist_p64"    "mnist"    "$DATA_DIR/mnist.mat"  "00:15:00"
write_main_dataset_job "02_main_personal_p64" "personal" "personal $AEM"        "00:25:00"
write_main_dataset_job "03_main_sift1m_p64"   "sift1m"   "$DATA_DIR/sift1m.mat" "01:15:00"

# ---------------------------------------------------------------------------
# 04..06: Scaling on personal (p = 8, 16, 32; p = 64 is in 02_main_personal_p64)
# ---------------------------------------------------------------------------
write_scaling_job() {
  local job_name="$1"
  local ntasks="$2"
  local walltime="$3"
  local exp_dir="$RESULTS_DIR/$job_name"
  mkdir -p "$exp_dir"

  cat > "$JOBS_DIR/${job_name}.sh" <<EOF
#!/bin/bash -l
#SBATCH --job-name=$job_name
#SBATCH --partition=rome
#SBATCH --exclude=cn48
$(node_sbatch_lines "$ntasks")
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=$walltime
#SBATCH --output=$exp_dir/slurm-%j.out

set -o pipefail
source "$ENV_SCRIPT"
export UCX_TLS=tcp,sm,self
export UCX_NET_DEVICES=ens10f0np0,bond0
export MPIR_CVAR_ASYNC_PROGRESS=1

SRC_DIR="$SCRIPT_DIR"
RESULTS_DIR="$RESULTS_DIR"
EXP_DIR="$exp_dir"
echo "$CSV_HEADER" > "\$EXP_DIR/times.csv"

echo "Job \$SLURM_JOB_ID on \$SLURM_JOB_NODELIST"

$COMMON_HELPERS
read_best_tile

for PART in 1 2 3; do
  run_step "part_\${PART}_personal_p${ntasks}_overlap" "\$SRC_DIR/part_\${PART}" personal "$AEM" -t "\$BEST_TILE"
done

save_sacct
EOF
}

write_scaling_job "04_scaling_p8"  8  "00:50:00"
write_scaling_job "05_scaling_p16" 16 "00:25:00"
write_scaling_job "06_scaling_p32" 32 "00:20:00"

# ---------------------------------------------------------------------------
# 07_p1_128cores_p64_nothread: Part 1 on personal, 64 procs x 2 cores, thread=0
# ---------------------------------------------------------------------------
mkdir -p "$RESULTS_DIR/07_p1_128cores_p64_nothread"
cat > "$JOBS_DIR/07_p1_128cores_p64_nothread.sh" <<EOF
#!/bin/bash -l
#SBATCH --job-name=07_p1_p64_t0
#SBATCH --partition=rome
#SBATCH --exclude=cn48
$(node_sbatch_lines 64)
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:15:00
#SBATCH --output=$RESULTS_DIR/07_p1_128cores_p64_nothread/slurm-%j.out

set -o pipefail
source "$ENV_SCRIPT"
export UCX_TLS=tcp,sm,self
export UCX_NET_DEVICES=ens10f0np0,bond0
export MPIR_CVAR_ASYNC_PROGRESS=0

SRC_DIR="$SCRIPT_DIR"
RESULTS_DIR="$RESULTS_DIR"
EXP_DIR="$RESULTS_DIR/07_p1_128cores_p64_nothread"
echo "$CSV_HEADER" > "\$EXP_DIR/times.csv"

echo "Job \$SLURM_JOB_ID on \$SLURM_JOB_NODELIST"

$COMMON_HELPERS
read_best_tile

run_step "part_1_personal_p64_t0_overlap"    "\$SRC_DIR/part_1" personal "$AEM" -t "\$BEST_TILE"
run_step "part_1_personal_p64_t0_no-overlap" "\$SRC_DIR/part_1" personal "$AEM" -t "\$BEST_TILE" --no-overlap
run_step "part_1_personal_p64_t0_comm-only"  "\$SRC_DIR/part_1" personal "$AEM" -t "\$BEST_TILE" --comm-only

save_sacct
EOF

# ---------------------------------------------------------------------------
# 08_p1_128cores_p128_nothread: Part 1 on personal, 128 procs x 1 core, thread=0
# ---------------------------------------------------------------------------
mkdir -p "$RESULTS_DIR/08_p1_128cores_p128_nothread"
cat > "$JOBS_DIR/08_p1_128cores_p128_nothread.sh" <<EOF
#!/bin/bash -l
#SBATCH --job-name=08_p1_p128_t0
#SBATCH --partition=rome
#SBATCH --exclude=cn48
$(node_sbatch_lines 128)
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:15:00
#SBATCH --output=$RESULTS_DIR/08_p1_128cores_p128_nothread/slurm-%j.out

set -o pipefail
source "$ENV_SCRIPT"
export UCX_TLS=tcp,sm,self
export UCX_NET_DEVICES=ens10f0np0,bond0
export MPIR_CVAR_ASYNC_PROGRESS=0

SRC_DIR="$SCRIPT_DIR"
RESULTS_DIR="$RESULTS_DIR"
EXP_DIR="$RESULTS_DIR/08_p1_128cores_p128_nothread"
echo "$CSV_HEADER" > "\$EXP_DIR/times.csv"

echo "Job \$SLURM_JOB_ID on \$SLURM_JOB_NODELIST"

$COMMON_HELPERS
read_best_tile

run_step "part_1_personal_p128_t0_overlap"    "\$SRC_DIR/part_1" personal "$AEM" -t "\$BEST_TILE"
run_step "part_1_personal_p128_t0_no-overlap" "\$SRC_DIR/part_1" personal "$AEM" -t "\$BEST_TILE" --no-overlap
run_step "part_1_personal_p128_t0_comm-only"  "\$SRC_DIR/part_1" personal "$AEM" -t "\$BEST_TILE" --comm-only

save_sacct
EOF

# ---------------------------------------------------------------------------
# 09_variance_part3_p64: Part 3 on personal x 5 times (+ knn-personal.mat)
# ---------------------------------------------------------------------------
mkdir -p "$RESULTS_DIR/09_variance_part3_p64"
cat > "$JOBS_DIR/09_variance_part3_p64.sh" <<EOF
#!/bin/bash -l
#SBATCH --job-name=09_var_p3_p64
#SBATCH --partition=rome
#SBATCH --exclude=cn48
$(node_sbatch_lines 64)
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:20:00
#SBATCH --output=$RESULTS_DIR/09_variance_part3_p64/slurm-%j.out

set -o pipefail
source "$ENV_SCRIPT"
export UCX_TLS=tcp,sm,self
export UCX_NET_DEVICES=ens10f0np0,bond0
export MPIR_CVAR_ASYNC_PROGRESS=1

SRC_DIR="$SCRIPT_DIR"
RESULTS_DIR="$RESULTS_DIR"
EXP_DIR="$RESULTS_DIR/09_variance_part3_p64"
echo "$CSV_HEADER" > "\$EXP_DIR/times.csv"

echo "Job \$SLURM_JOB_ID on \$SLURM_JOB_NODELIST"

$COMMON_HELPERS
read_best_tile

# Run 1 also writes the required submission file knn-personal.mat
run_step "part_3_personal_p64_run1" "\$SRC_DIR/part_3" personal "$AEM" -t "\$BEST_TILE" -o "\$EXP_DIR/knn-personal.mat"

for RUN in 2 3 4 5; do
  run_step "part_3_personal_p64_run\${RUN}" "\$SRC_DIR/part_3" personal "$AEM" -t "\$BEST_TILE"
done

save_sacct
EOF

# ---------------------------------------------------------------------------
# 10_gist1m_part3_p64: Part 3 on gist1m (once), 64 procs x 2 cores, thread=1
# ---------------------------------------------------------------------------
mkdir -p "$RESULTS_DIR/10_gist1m_part3_p64"
cat > "$JOBS_DIR/10_gist1m_part3_p64.sh" <<EOF
#!/bin/bash -l
#SBATCH --job-name=10_gist1m_p3
#SBATCH --partition=rome
#SBATCH --exclude=cn48
$(node_sbatch_lines 64)
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:45:00
#SBATCH --output=$RESULTS_DIR/10_gist1m_part3_p64/slurm-%j.out

set -o pipefail
source "$ENV_SCRIPT"
export UCX_TLS=tcp,sm,self
export UCX_NET_DEVICES=ens10f0np0,bond0
export MPIR_CVAR_ASYNC_PROGRESS=1

SRC_DIR="$SCRIPT_DIR"
RESULTS_DIR="$RESULTS_DIR"
EXP_DIR="$RESULTS_DIR/10_gist1m_part3_p64"
echo "$CSV_HEADER" > "\$EXP_DIR/times.csv"

echo "Job \$SLURM_JOB_ID on \$SLURM_JOB_NODELIST"

$COMMON_HELPERS
read_best_tile

run_step "part_3_gist1m_p64_overlap" "\$SRC_DIR/part_3" "$DATA_DIR/gist1m.mat" -t "\$BEST_TILE"

save_sacct
EOF

# ---------------------------------------------------------------------------
# Collector script: merges all times.csv and gathers fresh sacct memory stats
# ---------------------------------------------------------------------------
cat > "$RESULTS_DIR/collect_results.sh" <<'EOF'
#!/bin/bash
# Run this on the login node after all jobs finish to build the combined
# times.csv and memory_summary.txt inside this results folder.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MASTER_CSV="$DIR/times.csv"
MEM_OUT="$DIR/memory_summary.txt"

echo "job,step,data,part,p,thread,total,max_comp,max_wait,max_reduce,mode,tile" > "$MASTER_CSV"
for f in "$DIR"/*/times.csv; do
  [[ -f "$f" ]] || continue
  tail -n +2 "$f" >> "$MASTER_CSV"
done

echo "Combined CSV written to: $MASTER_CSV ($(($(wc -l < "$MASTER_CSV") - 1)) rows)"

if [[ -f "$DIR/job_ids.txt" ]] && command -v sacct >/dev/null 2>&1; then
  JOB_LIST="$(paste -sd, "$DIR/job_ids.txt")"
  sacct -j "$JOB_LIST" -o JobID,JobName%28,NTasks,AllocCPUS,NodeList%20,Elapsed,MaxRSS,State > "$MEM_OUT"
  echo "Memory & accounting summary written to: $MEM_OUT"
else
  {
    for f in "$DIR"/*/sacct.txt; do
      [[ -f "$f" ]] || continue
      echo "=== $(basename "$(dirname "$f")") ==="
      cat "$f"
      echo
    done
  } > "$MEM_OUT"
  echo "Aggregated sacct logs written to: $MEM_OUT"
fi
EOF
chmod +x "$RESULTS_DIR/collect_results.sh"
chmod +x "$JOBS_DIR"/*.sh

# ---------------------------------------------------------------------------
# Submit jobs (or print plan on --dry-run)
# ---------------------------------------------------------------------------
DEPENDENT_JOBS=(
  "01_main_mnist_p64"
  "02_main_personal_p64"
  "03_main_sift1m_p64"
  "04_scaling_p8"
  "05_scaling_p16"
  "06_scaling_p32"
  "07_p1_128cores_p64_nothread"
  "08_p1_128cores_p128_nothread"
  "09_variance_part3_p64"
)
if [[ "$SKIP_GIST" -eq 0 ]]; then
  DEPENDENT_JOBS+=("10_gist1m_part3_p64")
fi

echo "Results directory: $RESULTS_DIR"
echo "AEM:               $AEM"
echo "Nodes per job:     $([[ "$NODES" -gt 0 ]] && echo "$NODES (explicit multi-node)" || echo "auto (Slurm decides)")"
echo "Skip gist1m:       $SKIP_GIST"
echo ""

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[DRY RUN] Generated scripts in $JOBS_DIR (strictly sequential chain):"
  echo "   1) 00_tune_tile.sh (submitted first)"
  step_num=2
  prev_name="00_tune_tile"
  for j in "${DEPENDENT_JOBS[@]}"; do
    if [[ "$step_num" -eq 2 ]]; then
      printf "  %2d) %s.sh (--dependency=afterok:%s)\n" "$step_num" "$j" "$prev_name"
    else
      printf "  %2d) %s.sh (--dependency=afterok:00_tune_tile,afterany:%s)\n" "$step_num" "$j" "$prev_name"
    fi
    prev_name="$j"
    step_num=$((step_num + 1))
  done
  echo ""
  echo "Re-run without --dry-run on Aristotle to submit."
  exit 0
fi

: > "$RESULTS_DIR/job_ids.txt"

TUNE_ID="$(sbatch --parsable "$JOBS_DIR/00_tune_tile.sh")"
echo "$TUNE_ID" >> "$RESULTS_DIR/job_ids.txt"
printf "Submitted %-30s -> Job ID %s\n" "00_tune_tile" "$TUNE_ID"

PREV_ID="$TUNE_ID"
for j in "${DEPENDENT_JOBS[@]}"; do
  if [[ "$PREV_ID" == "$TUNE_ID" ]]; then
    DEP="afterok:${TUNE_ID}"
  else
    DEP="afterok:${TUNE_ID},afterany:${PREV_ID}"
  fi
  JID="$(sbatch --parsable --dependency="$DEP" "$JOBS_DIR/${j}.sh")"
  echo "$JID" >> "$RESULTS_DIR/job_ids.txt"
  printf "Submitted %-30s -> Job ID %s (%s)\n" "$j" "$JID" "$DEP"
  PREV_ID="$JID"
done

echo ""
echo "All jobs submitted! Monitor progress with:"
echo "  squeue -u \$USER"
echo ""
echo "When all jobs complete, merge all CSVs and memory stats with:"
echo "  $RESULTS_DIR/collect_results.sh"

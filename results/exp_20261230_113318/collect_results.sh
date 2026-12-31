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

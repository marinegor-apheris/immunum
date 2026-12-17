#!/bin/bash
# genairr v2: the v1 genairr.parquet regenerated for every available species x chain pair with a constant-region tail after the
# domain, plus the bovine-ultralong and VHH populations, packed into one segment-only file (nothing teacher-numbered).
# Usage: run_v2.sh [N per pair = 100000]; needs the GenAIRR venv at ~/gen-venv (disk: ~1.5 GB per batch of species, then slimmed).
set -euo pipefail
N=${1:-100000}
cd ~/v2
G=~/gen-venv/bin/python
SPECIES=(alpaca cat chicken cow cynomolgus dog dromedary ferret goat gorilla horse human mouse mouse_c57bl6j pig platypus rabbit rat rabbit rhesus salmon sheep trout zebrafish)
SPECIES=($(printf '%s\n' "${SPECIES[@]}" | awk '!seen[$0]++'))
SLIMS=()
for ((i = 0; i < ${#SPECIES[@]}; i += 6)); do
  batch=("${SPECIES[@]:i:6}")
  args=(); for s in "${batch[@]}"; do args+=(-s "$s"); done
  out=batch_$((i / 6))
  [ -f $out.slim.parquet ] || {
    $G ~/genairr_dataset.py "${args[@]}" -c all -n $N --tail-rate 0.7 --shm-rate 0.05 --workers 8 --no-progress -o $out.parquet
    $G ~/build_segment_v2.py slim $out.parquet $out.slim.parquet
    rm -f $out.parquet
  }
  SLIMS+=($out.slim.parquet)
done
for p in cow_ultralong vhh; do
  [ -f $p.slim.parquet ] || $G ~/build_segment_v2.py slim $p.parquet $p.slim.parquet
  SLIMS+=($p.slim.parquet)
done
$G ~/build_segment_v2.py pack genairr_v2.parquet "${SLIMS[@]}"
echo done > genairr_v2.done

#!/usr/bin/env bash
# Recompute *_metrics.npz for all gait×vx rollouts with GO-M8010-6 P_elec formula.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
ANAL="$ROOT/../dial_mpc/scripts/analyze_go2_gait_power.py"

ok=0
for gait in walk trot canter gallop; do
  for d in "$ROOT/$gait"/run_vx*; do
    [[ -d "$d" ]] || continue
    npz=$(ls -1t "$d"/*_rollout.npz 2>/dev/null | head -1 || true)
    [[ -n "${npz:-}" ]] || continue
    tag="${d##*run_vx}"
    echo "[RE] $gait vx=$tag"
    python3 "$ANAL" "$npz" --gait "$gait" --default-vx "$tag" >/dev/null
    ok=$((ok + 1))
  done
done
echo "Reanalyzed $ok rollouts"
python3 "$ROOT/summarize_campaign.py" || true

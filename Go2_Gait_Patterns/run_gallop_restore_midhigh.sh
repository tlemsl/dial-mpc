#!/usr/bin/env bash
# Re-run gallop vx>=0.8 with reward_gaits=0.1. Keep vx<=0.5 (rg=0.3) as-is.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
MPC_ROOT="$(cd "$ROOT/.." && pwd)"
LOG_DIR="$ROOT/_logs"
mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d-%H%M%S)"
LOG="$LOG_DIR/gallop_restore_midhigh_${STAMP}.log"
VX_LIST=(0.8 1.1 1.4 1.7 2.0)

vx_tag() { printf '%.1f' "$1"; }

echo "Gallop restore mid/high (rg=0.1): $LOG" | tee "$LOG"
python3 "$ROOT/generate_vx_grid.py" >>"$LOG" 2>&1

ok=0
fail=0
gait=gallop

for vx in "${VX_LIST[@]}"; do
  tag="$(vx_tag "$vx")"
  cfg="$ROOT/$gait/unitree_go2_${gait}_vx${tag}.yaml"
  outdir="$ROOT/$gait/run_vx${tag}"
  if ! grep -q 'reward_gaits: 0.1' "$cfg"; then
    echo "[BAD ] $cfg missing reward_gaits: 0.1" | tee -a "$LOG"
    fail=$((fail + 1))
    continue
  fi
  echo "[RM  ] $outdir" | tee -a "$LOG"
  rm -rf "$outdir"
  echo "[RUN ] $gait vx=$tag  $(date -Is)" | tee -a "$LOG"
  set +e
  (
    cd "$ROOT/$gait"
    dial-mpc --config "unitree_go2_${gait}_vx${tag}.yaml" --no-server
  ) >>"$LOG" 2>&1
  rc=$?
  set -e
  if [[ $rc -eq 0 ]] && compgen -G "$outdir/*_rollout.npz" > /dev/null; then
    echo "[OK  ] $gait vx=$tag" | tee -a "$LOG"
    npz=$(ls -1t "$outdir"/*_rollout.npz | head -1)
    python3 "$MPC_ROOT/dial_mpc/scripts/analyze_go2_gait_power.py" \
      "$npz" --gait gallop --default-vx "$tag" >>"$LOG" 2>&1 || true
    ok=$((ok + 1))
  else
    echo "[FAIL] $gait vx=$tag rc=$rc" | tee -a "$LOG"
    fail=$((fail + 1))
  fi
done

echo "Kept vx=0.2,0.5 (reward_gaits=0.3)." | tee -a "$LOG"
echo "Done ok=$ok fail=$fail  log=$LOG" | tee -a "$LOG"

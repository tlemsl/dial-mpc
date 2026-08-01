#!/usr/bin/env bash
# Run all gait × vx dial-mpc configs (skip completed run_vx*/ *_rollout.npz).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
MPC_ROOT="$(cd "$ROOT/.." && pwd)"
LOG_DIR="$ROOT/_logs"
mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d-%H%M%S)"
LOG="$LOG_DIR/campaign_${STAMP}.log"

GAITS=(walk trot canter gallop)
VX_LIST=(0.2 0.5 0.8 1.1 1.4 1.7 2.0)

echo "Campaign log: $LOG" | tee "$LOG"
echo "MPC_ROOT=$MPC_ROOT" | tee -a "$LOG"

ok=0
skip=0
fail=0

vx_tag() {
  # bash printf one decimal (2 → 2.0)
  printf '%.1f' "$1"
}

for gait in "${GAITS[@]}"; do
  for vx in "${VX_LIST[@]}"; do
    tag="$(vx_tag "$vx")"
    cfg="$ROOT/$gait/unitree_go2_${gait}_vx${tag}.yaml"
    outdir="$ROOT/$gait/run_vx${tag}"
    # tolerate legacy run_vx2 (no trailing .0) from older generator
    if ! compgen -G "$outdir/*_rollout.npz" > /dev/null; then
      if [[ "$tag" == *.0 ]]; then
        alt="$ROOT/$gait/run_vx${tag%.0}"
        if compgen -G "$alt/*_rollout.npz" > /dev/null; then
          outdir="$alt"
        fi
      fi
    fi
    if compgen -G "$outdir/*_rollout.npz" > /dev/null; then
      echo "[SKIP] $gait vx=$tag (rollout exists)" | tee -a "$LOG"
      skip=$((skip + 1))
      # backfill metrics if missing
      if ! compgen -G "$outdir/*_metrics.npz" > /dev/null; then
        npz=$(ls -1t "$outdir"/*_rollout.npz | head -1)
        python3 "$MPC_ROOT/dial_mpc/scripts/analyze_go2_gait_power.py" \
          "$npz" --gait "$gait" --default-vx "$tag" >>"$LOG" 2>&1 || true
      fi
      continue
    fi
    if [[ ! -f "$cfg" ]]; then
      echo "[MISS] $cfg" | tee -a "$LOG"
      fail=$((fail + 1))
      continue
    fi
    echo "[RUN ] $gait vx=$tag  $(date -Is)" | tee -a "$LOG"
    set +e
    (
      cd "$ROOT/$gait"
      dial-mpc --config "unitree_go2_${gait}_vx${tag}.yaml" --no-server
    ) >>"$LOG" 2>&1
    rc=$?
    set -e
    outdir="$ROOT/$gait/run_vx${tag}"
    if [[ $rc -eq 0 ]] && compgen -G "$outdir/*_rollout.npz" > /dev/null; then
      echo "[OK  ] $gait vx=$tag" | tee -a "$LOG"
      npz=$(ls -1t "$outdir"/*_rollout.npz | head -1)
      python3 "$MPC_ROOT/dial_mpc/scripts/analyze_go2_gait_power.py" \
        "$npz" --gait "$gait" --default-vx "$tag" >>"$LOG" 2>&1 || true
      ok=$((ok + 1))
    else
      echo "[FAIL] $gait vx=$tag rc=$rc" | tee -a "$LOG"
      fail=$((fail + 1))
    fi
  done
done

echo "Done ok=$ok skip=$skip fail=$fail  log=$LOG" | tee -a "$LOG"

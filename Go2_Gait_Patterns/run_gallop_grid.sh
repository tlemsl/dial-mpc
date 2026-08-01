#!/usr/bin/env bash
# Re-run gallop vx grid with reward_gaits=0.3 (gait params unchanged).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
MPC_ROOT="$(cd "$ROOT/.." && pwd)"
LOG_DIR="$ROOT/_logs"
mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d-%H%M%S)"
LOG="$LOG_DIR/gallop_rg0.3_${STAMP}.log"
FORCE="${FORCE:-1}"
# Focus on speeds where gallop is meaningful; still include low vx for comparison.
VX_LIST=(0.2 0.5 0.8 1.1 1.4 1.7 2.0)

vx_tag() { printf '%.1f' "$1"; }

echo "Gallop reward_gaits=0.3 campaign: $LOG" | tee "$LOG"

ok=0
skip=0
fail=0
gait=gallop

for vx in "${VX_LIST[@]}"; do
  tag="$(vx_tag "$vx")"
  cfg="$ROOT/$gait/unitree_go2_${gait}_vx${tag}.yaml"
  outdir="$ROOT/$gait/run_vx${tag}"
  if [[ "$FORCE" == "1" && -d "$outdir" ]]; then
    echo "[RM  ] $outdir" | tee -a "$LOG"
    rm -rf "$outdir"
  fi
  if [[ "$FORCE" != "1" ]] && compgen -G "$outdir/*_rollout.npz" > /dev/null; then
    echo "[SKIP] $gait vx=$tag" | tee -a "$LOG"
    skip=$((skip + 1))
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

echo "Done ok=$ok skip=$skip fail=$fail  log=$LOG" | tee -a "$LOG"
echo "Post: python3 $ROOT/gallop/_diag_track.py" | tee -a "$LOG"

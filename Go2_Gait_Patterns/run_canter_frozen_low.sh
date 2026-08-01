#!/usr/bin/env bash
# Fill canter/run_vx{0.2,0.5,0.8} with frozen gait params (high-band already copied).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
MPC_ROOT="$(cd "$ROOT/.." && pwd)"
LOG_DIR="$ROOT/_logs"
mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d-%H%M%S)"
LOG="$LOG_DIR/canter_frozen_low_${STAMP}.log"
FORCE="${FORCE:-0}"
VX_LIST=(0.2 0.5 0.8)

vx_tag() { printf '%.1f' "$1"; }

echo "Canter frozen low-speed log: $LOG" | tee "$LOG"

ok=0
skip=0
fail=0
gait=canter

for vx in "${VX_LIST[@]}"; do
  tag="$(vx_tag "$vx")"
  cfg="$ROOT/$gait/unitree_go2_${gait}_vx${tag}.yaml"
  outdir="$ROOT/$gait/run_vx${tag}"
  if [[ "$FORCE" == "1" && -d "$outdir" ]]; then
    # do not touch archive_baseline
    echo "[RM  ] $outdir" | tee -a "$LOG"
    rm -rf "$outdir"
  fi
  if [[ "$FORCE" != "1" ]] && compgen -G "$outdir/*_rollout.npz" > /dev/null; then
    echo "[SKIP] $gait vx=$tag" | tee -a "$LOG"
    skip=$((skip + 1))
    continue
  fi
  mkdir -p "$outdir"
  echo "[RUN ] $gait vx=$tag  $(date -Is)" | tee -a "$LOG"
  set +e
  (
    cd "$ROOT/$gait"
    dial-mpc --config "unitree_go2_${gait}_vx${tag}.yaml" --no-server
  ) >>"$LOG" 2>&1
  rc=$?
  set -e
  if [[ $rc -eq 0 ]] && compgen -G "$outdir/*_rollout.npz" > /dev/null; then
    echo "frozen canter (duty=0.55 cad=3.5 amp=0.10 rg=0.3)" > "$outdir/FROZEN_FROM.txt"
    echo "[OK  ] $gait vx=$tag" | tee -a "$LOG"
    npz=$(ls -1t "$outdir"/*_rollout.npz | head -1)
    python3 "$MPC_ROOT/dial_mpc/scripts/analyze_go2_gait_power.py" \
      "$npz" --gait canter --default-vx "$tag" >>"$LOG" 2>&1 || true
    ok=$((ok + 1))
  else
    echo "[FAIL] $gait vx=$tag rc=$rc" | tee -a "$LOG"
    fail=$((fail + 1))
  fi
done

echo "Done ok=$ok skip=$skip fail=$fail  log=$LOG" | tee -a "$LOG"

#!/usr/bin/env bash
# Canter high-band gait-param retune @ 1.7.
# reward_gaits fixed at 0.3; sweep duty / cadence / amp only.
# Never deletes canter/run_vx* or prior mid-band tune runs.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
MPC_ROOT="$(cd "$ROOT/.." && pwd)"
TUNE="$ROOT/canter/tune"
LOG_DIR="$ROOT/_logs"
mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d-%H%M%S)"
LOG="$LOG_DIR/canter_tune_gait_rg0.3_1.7_${STAMP}.log"
FORCE="${FORCE:-0}"

CFGS=(
  vx1.7_d055_c4.0_a10_rg0.3.yaml
  vx1.7_d055_c4.5_a10_rg0.3.yaml
  vx1.7_d055_c5.0_a10_rg0.3.yaml
  vx1.7_d050_c4.0_a10_rg0.3.yaml
  vx1.7_d045_c4.0_a10_rg0.3.yaml
  vx1.7_d060_c4.0_a10_rg0.3.yaml
  vx1.7_d055_c4.0_a12_rg0.3.yaml
  vx1.7_d050_c4.5_a12_rg0.3.yaml
)

echo "Canter gait-param @1.7 (rg=0.3) log: $LOG" | tee "$LOG"
echo "Ref already done: d055_c3.5_a10_rg0.3 (mid-band winner)" | tee -a "$LOG"

ok=0
skip=0
fail=0

for cfg_name in "${CFGS[@]}"; do
  cfg="$TUNE/$cfg_name"
  tag="${cfg_name%.yaml}"
  out_rel="$(awk -F': *' '/^output_dir:/{print $2; exit}' "$cfg")"
  outdir="$TUNE/$out_rel"
  vx="$(awk -F': *' '/^default_vx:/{print $2; exit}' "$cfg")"

  if [[ "$FORCE" == "1" && -d "$outdir" ]]; then
    echo "[RM  ] $outdir" | tee -a "$LOG"
    rm -rf "$outdir"
  fi
  if [[ "$FORCE" != "1" ]] && compgen -G "$outdir/*_rollout.npz" > /dev/null; then
    echo "[SKIP] $tag" | tee -a "$LOG"
    skip=$((skip + 1))
    continue
  fi
  if [[ ! -f "$cfg" ]]; then
    echo "[MISS] $cfg" | tee -a "$LOG"
    fail=$((fail + 1))
    continue
  fi

  echo "[RUN ] $tag  $(date -Is)" | tee -a "$LOG"
  set +e
  (
    cd "$TUNE"
    dial-mpc --config "$cfg_name" --no-server
  ) >>"$LOG" 2>&1
  rc=$?
  set -e

  if [[ $rc -eq 0 ]] && compgen -G "$outdir/*_rollout.npz" > /dev/null; then
    echo "[OK  ] $tag" | tee -a "$LOG"
    npz=$(ls -1t "$outdir"/*_rollout.npz | head -1)
    python3 "$MPC_ROOT/dial_mpc/scripts/analyze_go2_gait_power.py" \
      "$npz" --gait canter --default-vx "$vx" >>"$LOG" 2>&1 || true
    ok=$((ok + 1))
  else
    echo "[FAIL] $tag rc=$rc" | tee -a "$LOG"
    fail=$((fail + 1))
  fi
done

echo "Done ok=$ok skip=$skip fail=$fail  log=$LOG" | tee -a "$LOG"
echo "Compare: python3 canter/tune/_compare_highband.py"

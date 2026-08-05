# Go2 gait patterns — power / τ–ω analysis

Gait × speed grid for battery-proxy / τ–ω study. Speeds: **0.2–2.0 m/s** in **0.3 m/s** steps  
(`0.2, 0.5, 0.8, 1.1, 1.4, 1.7, 2.0`) × gaits `walk | trot | canter | gallop`.

## Layout

```text
Go2_Gait_Patterns/
  generate_vx_grid.py      # regenerate all yaml
  run_vx_grid.sh           # batch dial-mpc --no-server
  {walk,trot,canter,gallop}/
    unitree_go2_<gait>_vx*.yaml
    run_vx*/               # html, states, *_rollout.npz, *_metrics.npz
  _logs/campaign_*.log
```

## Speed-dependent MPC scaling

| \(v_x\) | `ramp_up_time` | `n_steps` | `Hsample` | `Hnode` | `Nsample` | `Ndiffuse_init` |
|---------|----------------|-----------|-----------|---------|-----------|-----------------|
| ≤ 0.8   | 1.0 s          | 400       | 16        | 4       | 2048      | 10              |
| 1.1–1.4 | 2.0 s          | 600       | 24        | 6       | 2048      | 12              |
| 1.7–2.0 | 3.0 s          | 800       | 32        | 8       | 3072      | 16 (+ `Ndiffuse=3`) |

Regenerate yaml after changing the table in `generate_vx_grid.py`:

```bash
python3 Go2_Gait_Patterns/generate_vx_grid.py
```

## Canter freeze (gait-track / energy study)

Frozen into all `canter/unitree_go2_canter_vx*.yaml` and env defaults:

| key | value |
|-----|-------|
| `gait_duty` | **0.55** |
| `gait_cadence` | **3.5** Hz |
| `gait_amplitude` | **0.10** |
| `reward_gaits` | **0.3** |

Layout:

```text
canter/
  run_vx*/              # frozen rollouts (energy grid)
  archive_baseline/     # pre-freeze default schedule (duty0.4 cad4 amp0.06 rg0.1)
  tune/                 # sweep artifacts (kept)
```

Prefer gait tracking over high-speed vx error for CoT / gait-pattern energy compare.
Tune notes: `canter/tune/README.md`.

## Gallop (speed-dependent reward_gaits)

Built-in gait params kept: `duty=0.3`, `cadence=3.5 Hz`, `amp=0.10`,
phases `[0, 0.05, 0.4, 0.35]` (FL/FR/RL/RR).

| \(v_x\) | `reward_gaits` | note |
|---------|----------------|------|
| ≤ 0.5 m/s | **0.3** | low-speed gait tracking boost |
| ≥ 0.8 m/s | **0.1** | default (full-grid raise hurt high-speed vx) |

Uniform `reward_gaits=0.3` grid overwrote the prior default runs (`FORCE=1`).
Mid/high cells were re-run with 0.1 after that finding.

```bash
FORCE=1 bash run_gallop_grid.sh   # regenerates yaml via generate_vx_grid.py first if needed
python3 gallop/_diag_track.py
```

## Walk tune conclusion (cadence 1.8 Hz)

Tuned walk params (frozen): `gait_cadence=1.8`, `gait_duty=0.72`,
`reward_gaits=0.3`, `reward_pitch=0.2`. Details: `walk/tune/`.

**Operating envelope (visual review, cad1.8 grid):**

| \(v_x\) range | Walk gait |
|---------------|-----------|
| ≤ ~1.4 m/s | Usable after cadence/reward tune |
| **≥ 1.7 m/s** | **Not suitable** — walk pattern cannot sustain clean locomotion; use trot / canter / gallop instead |

Further walk gait-pattern tuning is stopped here. Power/CoT at \(v_x\ge 1.7\) for walk may still exist as rollout artifacts, but they are **out of the intended walk regime**.

```bash
cd /workspace/Documents/wolf-quadruped/MPC/dial-mpc/Go2_Gait_Patterns
FORCE=1 bash run_walk_grid.sh   # optional re-run; walk/run_vx*
```

## Batch run all gaits (container, JAX/CUDA)

```bash
cd /workspace/Documents/wolf-quadruped/MPC/dial-mpc/Go2_Gait_Patterns
bash run_vx_grid.sh
```

- Uses `dial-mpc --config … --no-server` (saves HTML/NPZ, no Flask hang).
- Skips cells that already have `run_vx*/ *_rollout.npz`.
- After each OK run, writes `*_metrics.npz` via `analyze_go2_gait_power.py`.

Single cell:

```bash
cd Go2_Gait_Patterns/walk
dial-mpc --config unitree_go2_walk_vx0.5.yaml --no-server
```

## Ground reaction force (GRF)

Replay each cell’s `*_states.npy` in MuJoCo (`mjx_scene_force.xml`), sum
`mj_contactForce` on floor–foot contacts (`FL/FR/RL/RR`). \(F_z>0\) = upward on robot.

```bash
# needs mujoco (e.g. nvidia-ros2)
cd /workspace/Documents/wolf-quadruped/MPC/dial-mpc
python3 Go2_Gait_Patterns/plot_go2_grf.py
```

Outputs (gitignored under `_analysis/`):

```text
_analysis/grf/
  {gait}_vx{vx}_grf.png      # 4-foot Fz(t)
  {gait}_vx{vx}_grf.npz      # time, F(T,4,3), Fz, peaks
  grf_peak_Fz_vs_vx.png
  grf_mean_sum_Fz_vs_vx.png
  grf_peak_Fz_per_foot_vs_vx.png
  grf_summary.csv
```

Committed summary copies: `docs/experiments/mpc/20260805_go2-gait-grf/` (parent repo).

## Motor electrical model (GO-M8010-6)

Copper-loss proxy (same form as \(P_\mathrm{Elec}^\mathrm{Losses}=(\tau_M/K_M)^2\)).
Hip/thigh use actuator planetary only; **calf has an extra gear** after the actuator
(\(\tau_\mathrm{max}^\mathrm{calf}=45.43\) vs \(\tau_\mathrm{max}^\mathrm{hip}=23.7\) Nm in MJCF/URDF):

\[
N_j=
\begin{cases}
N & \text{hip, thigh}\\
N\,N_\mathrm{extra} & \text{calf}
\end{cases}
\qquad
P_\mathrm{elec}
=\sum_j\left(\frac{\tau_{\mathrm{joint},j}}{K_M N_j}\right)^2
=\sum_j I_j^2
\]

| Symbol | Value | Source |
|--------|-------|--------|
| \(N\) | **6.33** | Unitree GO-M8010-6 planetary |
| \(N_\mathrm{extra}\) | **45.43/23.7 ≈ 1.916** | calf vs hip τ_max (MJCF knee ctrlrange) |
| \(K_t\) (hip/thigh) | **0.63895** Nm/A | Unitree datasheet (actuator-output side) |
| \(K_M\) (motor) | \(K_t/N\approx\) **0.10094** Nm/A | \(\tau_\mathrm{motor}=\tau_\mathrm{joint}/N_j\) |
| \(m\) | 15 kg | CoT weight placeholder |
| \(\eta\) | 0.8 | \(P_\mathrm{batt}\approx P_\mathrm{mech}/\eta\) only |

Sim τ is **joint** torque → use \(\tau/(K_M N_j)\). Same joint τ on the calf implies lower motor current than hip/thigh.  
Note: formula as written has no \(R\) (∝ \(I^2\); not W unless \(R=1\,\Omega\)).

**References (teardown / datasheet):**

- [Simplexity — Unitree Go2 Motor Teardown](https://www.simplexitypd.com/blog/unitree-go2-motor-teardown/) (planetary ≈6.22:1; rotor-side Ke/Kt)
- [Simplexity — Go2 Quadruped Teardown](https://www.simplexitypd.com/blog/unitree-go2-quadruped-robot-dog-teardown/)
- [GO-M8010-6 Motor Manual](https://techshare.co.jp/faq/wp-content/uploads/2023/12/GO-M8010-6_Motor_Data_User_Manual_V1.0.pdf) (\(K_t\), \(N\), \(\tau_\mathrm{max}\))

Handoff package `ToPhd_JH/` (gitignored) has the full Korean derivation in its README. Reanalyze after formula changes:

```bash
bash Go2_Gait_Patterns/reanalyze_all_power.sh
```

## NPZ fields (5 groups)

| Group | Keys |
|-------|------|
| 1 Mechanical | `P_joint`, `P_mech_pos`, `P_mech_abs`, `mean_P_mech_*` |
| 2 Electrical | `I_est`, `P_joule`, `P_elec`, `P_batt_eta`, `motor_kt`, `motor_kt_per_joint`, `motor_km`, `gear_ratio_n`, `knee_extra_gear`, `gear_ratio_per_joint`, `eta` |
| 3 CoT | `CoT_pos`, `CoT_abs`, `CoT_elec`, `CoT_batt_eta`, `mean_vx_steady` |
| 4 τ–ω | `tau`, `q_dot`, `tau_abs_p90/max`, `qdot_abs_p90/max`, `quad_q1..q4`, `frac_*`, `drive_mask`, `brake_mask` |
| 5 Cycle | `foot_contact`, `duty_ratio`, `peak_tau`, `peak_tau_time`, `swing_mean_abs_qdot` |

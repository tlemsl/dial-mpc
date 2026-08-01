# Canter high-speed retune (\(v_x \ge 1.1\))

**Frozen (2026-08-02)** into `canter/unitree_go2_canter_vx*.yaml` + `run_vx*`:  
`duty=0.55`, `cadence=3.5`, `amp=0.10`, `reward_gaits=0.3`  
(pre-freeze baselines → `canter/archive_baseline/`).

Tune artifacts remain here under `tune/run_*`.

## Why

At \(v_x\ge 1.1\): velocity still OK-ish, but contact match / FR–RL phase sync degrade;
actual duty ~0.6–0.7 ≫ schedule 0.4; flight≈0.

## Phase 1 — sweep @ 1.4 m/s

| tag | duty | cadence | amp | reward_gaits | intent |
|-----|------|---------|-----|--------------|--------|
| `baseline` | 0.40 | 4.0 | 0.06 | 0.1 | existing `../run_vx1.4` |
| `default_rg0.3` | 0.40 | 4.0 | 0.06 | **0.3** | reward-only |
| `d055_c3.5_a08_rg0.3` | **0.55** | **3.5** | **0.08** | 0.3 | balanced |
| `d065_c3.5_a08_rg0.3` | **0.65** | 3.5 | 0.08 | 0.3 | match actual duty |
| `d055_c3.0_a08_rg0.3` | 0.55 | **3.0** | 0.08 | 0.3 | slower cadence |
| `d055_c4.0_a08_rg0.3` | 0.55 | 4.0 | 0.08 | 0.3 | keep cadence |
| `d055_c3.5_a10_rg0.3` | 0.55 | 3.5 | **0.10** | 0.3 | taller swing |

```bash
cd Go2_Gait_Patterns
bash run_canter_tune.sh          # phase-1 @ 1.4
python3 canter/tune/_compare.py
```

## Phase 1 result @ 1.4

| cfg | err% | cMatch | FRsync | note |
|-----|------|--------|--------|------|
| baseline | 8.4 | 0.71 | 0.75 | |
| default_rg0.3 | 12.7 | 0.81 | 0.82 | rg alone hurts vx |
| d055_c3.5_a08 | 9.2 | 0.88 | 0.90 | |
| d065_c3.5_a08 | 11.2 | 0.86 | 0.86 | |
| d055_c3.0_a08 | 9.5 | 0.88 | 0.90 | |
| d055_c4.0_a08 | 11.0 | 0.87 | 0.90 | |
| **d055_c3.5_a10** | **7.5** | **0.88** | **0.93** | **winner** |

Frozen candidate: `duty=0.55`, `cadence=3.5`, `amp=0.10`, `reward_gaits=0.3`.

## Phase 2 — winner vs baseline (\(v_x \ge 1.1\))

Params: `duty=0.55`, `cadence=3.5`, `amp=0.10`, `reward_gaits=0.3`. Baseline untouched.

| vx | cfg | err% | cMatch | FRsync |
|----|-----|------|--------|--------|
| 1.1 | baseline / winner | 7.1 / **5.6** | 0.76 / **0.89** | 0.89 / **0.93** |
| 1.4 | baseline / winner | 8.4 / **7.5** | 0.71 / **0.88** | 0.75 / **0.93** |
| 1.7 | baseline / winner | **4.7** / 8.6 | 0.67 / **0.88** | 0.61 / **0.88** |
| 2.0 | baseline / winner | **5.8** / 11.2 | 0.65 / **0.83** | 0.59 / **0.84** |

Trade-off: **gait character (cMatch / FRsync) clearly better**; at 1.7–2.0 **vx tracking slightly worse** (rg=0.3 pulls toward schedule).

```bash
bash run_canter_tune_phase2.sh
python3 canter/tune/_compare_phase2.py
```

Freeze into `generate_vx_grid.py` only after visual + diag OK.

## Phase 3 — high-band gait-param retune @ 1.7 / 2.0

**Focus: `gait_duty` / `gait_cadence` / `gait_amplitude` only.**  
`reward_gaits` fixed at **0.3**. Prior mid-band / baseline runs kept.

| tag | duty | cadence | amp | axis |
|-----|------|---------|-----|------|
| `d055_c3.5_a10` | 0.55 | 3.5 | 0.10 | mid-band winner (already @ rg0.3) |
| `d055_c4.0_a10` | 0.55 | **4.0** | 0.10 | cadence |
| `d055_c4.5_a10` | 0.55 | **4.5** | 0.10 | cadence |
| `d055_c5.0_a10` | 0.55 | **5.0** | 0.10 | cadence |
| `d045_c4.0_a10` | **0.45** | 4.0 | 0.10 | duty ↓ |
| `d050_c4.0_a10` | **0.50** | 4.0 | 0.10 | duty |
| `d060_c4.0_a10` | **0.60** | 4.0 | 0.10 | duty ↑ |
| `d055_c4.0_a12` | 0.55 | 4.0 | **0.12** | amp |
| `d050_c4.5_a12` | 0.50 | 4.5 | **0.12** | combo |

```bash
bash run_canter_tune_highband.sh
python3 canter/tune/_compare_highband.py
```

### Phase 3 result @ 1.7 (`rg=0.3`)

| cfg | err% | cMatch | FRsync | note |
|-----|------|--------|--------|------|
| baseline | **4.7** | 0.67 | 0.61 | best vx, weak gait |
| **d055_c3.5_a10** | **8.6** | **0.88** | **0.88** | **still best tune** |
| d055_c4.0_a12 | 9.6 | 0.81 | 0.93 | sync↑, vx/cMatch↓ |
| d045/d060_c4.0_a10 | ~10 | ~0.83 | ~0.90 | duty sweep no win |
| c4.5 / c5.0 | ~11 | 0.71–0.75 | 0.69–0.77 | cadence↑ hurts |

Cadence/duty/amp variants did **not** beat mid-band winner. Keep  
`duty=0.55, cadence=3.5, amp=0.10, reward_gaits=0.3` for 1.7/2.0  
(already under `run_vx1.7_*` / `run_vx2.0_d055_c3.5_a10_rg0.3`).

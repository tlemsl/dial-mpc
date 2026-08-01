# Walk retune — concluded

## Frozen params

| key | value |
|-----|-------|
| `gait_cadence` | **1.8** Hz |
| `gait_duty` | 0.72 |
| `gait_amplitude` | 0.08 |
| `reward_gaits` | 0.3 |
| `reward_pitch` | 0.2 |

Applied to all `walk/unitree_go2_walk_vx*.yaml` via `generate_vx_grid.py`.

## Conclusion

- Default walk (`cadence=1.0`) failed above ~0.5 m/s (under-speed / front-bound look).
- Cadence sweep @ 0.8 (1.6 / 1.8 / 2.0) all looked good visually; **1.8** chosen as default.
- **Visual review of the cad1.8 speed grid:** walk is not a viable gait pattern for **\(v_x \ge 1.7\) m/s**. Prefer trot (or faster gaits) in that band.
- Walk gait-pattern tuning stops here.

## Cadence sweep @ 0.8 (reference)

| cfg | mean_vx | err | note |
|-----|---------|-----|------|
| baseline cad1.0 | 0.62 | 23% | poor |
| cad1.6 / 1.8 / 2.0 | ~0.75 | ~5–7% | visually OK; froze **1.8** |

# Wolf MJX model

This directory contains the lightweight Wolf MJCF model used by DIAL-MPC.

## Files

- `build_mjx_model.py`: generates model XML from `URDF/Wolf/urdf/Wolf.urdf`
- `mjx_wolf_force.xml`: Wolf dynamics + actuators (generated)
- `mjx_scene_force.xml`: floor/lighting scene include

## Regenerate

From repository root:

```bash
python3 MPC/dial-mpc/dial_mpc/models/wolf/build_mjx_model.py --skip-check
```

If MuJoCo/Brax are installed in your Python environment, you can run the smoke
checks as well:

```bash
python3 MPC/dial-mpc/dial_mpc/models/wolf/build_mjx_model.py --check-mjx
```

The model intentionally uses simple primitive collision geometry for MJX
stability and reproducible standing/trot demonstrations.

#!/usr/bin/env python3
"""Interactive viewer to inspect Wolf collision/contact setup."""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import mujoco.viewer


def _default_scene() -> Path:
    return (
        Path(__file__).resolve().parents[1]
        / "models"
        / "wolf"
        / "urdf2mjcf"
        / "wolf_convex_collision_noinertial_scene.xml"
    )


def _style_geoms(model: mujoco.MjModel, show_visual: bool) -> None:
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if "collision" in name:
            # Collision geoms: red/orange to inspect contact shapes.
            model.geom_rgba[i] = [0.95, 0.25, 0.15, 0.65]
        elif "_visual_" in name:
            # Visual meshes: make translucent for overlap inspection.
            alpha = 0.35 if show_visual else 0.0
            model.geom_rgba[i] = [0.70, 0.75, 0.80, alpha]


def _print_contact_pairs(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    if data.ncon == 0:
        print("contacts: none")
        return
    print(f"contacts: {data.ncon}")
    for i in range(data.ncon):
        c = data.contact[i]
        g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or f"geom{c.geom1}"
        g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or f"geom{c.geom2}"
        print(f"  - {g1} <-> {g2}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene",
        type=Path,
        default=_default_scene(),
        help="Wolf scene xml path",
    )
    parser.add_argument(
        "--hide-visual",
        action="store_true",
        help="hide visual meshes and show only collision primitives",
    )
    parser.add_argument(
        "--print-contacts-every",
        type=int,
        default=120,
        help="print contact geom pairs every N sim steps (0 disables)",
    )
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(args.scene))
    data = mujoco.MjData(model)
    _style_geoms(model, show_visual=not args.hide_visual)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
        viewer.cam.distance = 2.0
        viewer.cam.azimuth = 140
        viewer.cam.elevation = -20
        step_count = 0
        print("Viewer started. Ctrl+C to quit.")
        while viewer.is_running():
            mujoco.mj_step(model, data)
            if args.print_contacts_every > 0 and step_count % args.print_contacts_every == 0:
                _print_contact_pairs(model, data)
            viewer.sync()
            step_count += 1


if __name__ == "__main__":
    main()

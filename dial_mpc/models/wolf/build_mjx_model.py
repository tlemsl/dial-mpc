#!/usr/bin/env python3
"""Build a lightweight Wolf MJCF model for DIAL-MPC/MJX.

This script reads the repository Wolf URDF for joint transforms/limits and emits
`mjx_wolf_force.xml` used by `dial_mpc.envs.wolf_env`.
"""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class JointSpec:
    name: str
    kind: str
    parent: str
    child: str
    xyz: str
    rpy: str
    axis: str
    lower: float | None
    upper: float | None
    effort: float | None


ROOT = Path(__file__).resolve().parents[5]
DEFAULT_URDF = ROOT / "URDF" / "Wolf" / "urdf" / "Wolf.urdf"
OUT_MODEL = Path(__file__).resolve().parent / "mjx_wolf_force.xml"
OUT_SCENE = Path(__file__).resolve().parent / "mjx_scene_force.xml"
# Keep meshdir relative to this generated xml so the model stays relocatable
# within the same repository layout.
MESHDIR_REL = "../../../../../URDF/Wolf/meshes"

REVOLUTE_ORDER = [
    "HAA_front_left_joint",
    "HFE_front_left_joint",
    "KFE_front_left_joint",
    "HAA_front_right_joint",
    "HFE_front_right_joint",
    "KFE_front_right_joint",
    "HAA_back_left_joint",
    "HFE_back_left_joint",
    "KFE_back_left_joint",
    "AFE_back_left_joint",
    "HAA_back_right_joint",
    "HFE_back_right_joint",
    "KFE_back_right_joint",
    "AFE_back_right_joint",
]

WOLF_STANDING_Q = {
    "HAA_front_left_joint": -0.0231,
    "HFE_front_left_joint": 0.3946,
    "KFE_front_left_joint": -0.2001,
    "HAA_front_right_joint": 0.0231,
    "HFE_front_right_joint": 0.3925,
    "KFE_front_right_joint": -0.1970,
    "HAA_back_left_joint": -0.0951,
    "HFE_back_left_joint": 0.4503,
    "KFE_back_left_joint": 0.1231,
    "AFE_back_left_joint": -0.0208,
    "HAA_back_right_joint": 0.0934,
    "HFE_back_right_joint": 0.4254,
    "KFE_back_right_joint": 0.1030,
    "AFE_back_right_joint": -0.0220,
}

LEG_LAYOUT = [
    {
        "name": "front_left",
        "hip_body": "Hip_front_left_link",
        "thigh_body": "Thigh_front_left_link",
        "shank_body": "Shank_front_left_link",
        "foot_body": "Foot_front_left_link",
        "site": "FL_foot",
        "hip_pos": "0.24 0.11 0.0",
        "lat_sign": 1.0,
        "haa": "HAA_front_left_joint",
        "hfe": "HFE_front_left_joint",
        "kfe": "KFE_front_left_joint",
        "afe": None,
    },
    {
        "name": "front_right",
        "hip_body": "Hip_front_right_link",
        "thigh_body": "Thigh_front_right_link",
        "shank_body": "Shank_front_right_link",
        "foot_body": "Foot_front_right_link",
        "site": "FR_foot",
        "hip_pos": "0.24 -0.11 0.0",
        "lat_sign": -1.0,
        "haa": "HAA_front_right_joint",
        "hfe": "HFE_front_right_joint",
        "kfe": "KFE_front_right_joint",
        "afe": None,
    },
    {
        "name": "back_left",
        "hip_body": "Hip_back_left_link",
        "thigh_body": "Thigh_back_left_link",
        "shank_body": "Shank_back_left_link",
        "ankle_body": "Ankle_back_left_link",
        "foot_body": "Foot_back_left_link",
        "site": "BL_foot",
        "hip_pos": "-0.24 0.10 0.0",
        "lat_sign": 1.0,
        "haa": "HAA_back_left_joint",
        "hfe": "HFE_back_left_joint",
        "kfe": "KFE_back_left_joint",
        "afe": "AFE_back_left_joint",
    },
    {
        "name": "back_right",
        "hip_body": "Hip_back_right_link",
        "thigh_body": "Thigh_back_right_link",
        "shank_body": "Shank_back_right_link",
        "ankle_body": "Ankle_back_right_link",
        "foot_body": "Foot_back_right_link",
        "site": "BR_foot",
        "hip_pos": "-0.24 -0.10 0.0",
        "lat_sign": -1.0,
        "haa": "HAA_back_right_joint",
        "hfe": "HFE_back_right_joint",
        "kfe": "KFE_back_right_joint",
        "afe": "AFE_back_right_joint",
    },
]


def parse_urdf(urdf_path: Path) -> dict[str, JointSpec]:
    root = ET.parse(urdf_path).getroot()
    joints: dict[str, JointSpec] = {}
    for joint in root.findall("joint"):
        name = joint.attrib["name"]
        kind = joint.attrib["type"]
        origin = joint.find("origin")
        axis = joint.find("axis")
        limit = joint.find("limit")
        parent = joint.find("parent")
        child = joint.find("child")
        joints[name] = JointSpec(
            name=name,
            kind=kind,
            parent=parent.attrib["link"] if parent is not None else "",
            child=child.attrib["link"] if child is not None else "",
            xyz=origin.attrib.get("xyz", "0 0 0") if origin is not None else "0 0 0",
            rpy=origin.attrib.get("rpy", "0 0 0") if origin is not None else "0 0 0",
            axis=axis.attrib.get("xyz", "0 0 1") if axis is not None else "0 0 1",
            lower=float(limit.attrib["lower"]) if limit is not None else None,
            upper=float(limit.attrib["upper"]) if limit is not None else None,
            effort=float(limit.attrib["effort"]) if limit is not None else None,
        )
    return joints


def parse_visual_meshes(urdf_path: Path) -> tuple[dict[str, str], dict[str, str]]:
    root = ET.parse(urdf_path).getroot()
    body_to_mesh: dict[str, str] = {}
    mesh_name_to_file: dict[str, str] = {}
    for link in root.findall("link"):
        link_name = link.attrib.get("name", "")
        mesh = link.find("./visual/geometry/mesh")
        if mesh is None:
            continue
        filename = mesh.attrib.get("filename", "").strip()
        if not filename:
            continue
        mesh_file = Path(filename).name
        mesh_name = Path(mesh_file).stem
        body_to_mesh[link_name] = mesh_name
        mesh_name_to_file[mesh_name] = mesh_file
    return body_to_mesh, mesh_name_to_file


def _indent(level: int) -> str:
    return "  " * level


def _joint_range(joints: dict[str, JointSpec], name: str) -> str:
    spec = joints[name]
    return f"{spec.lower} {spec.upper}"


def _append_visual_if_exists(
    lines: list[str], level: int, body_name: str, body_to_mesh: dict[str, str]
) -> None:
    mesh_name = body_to_mesh.get(body_name)
    if not mesh_name:
        return
    lines.append(
        f'{_indent(level)}<geom type="mesh" mesh="{mesh_name}" contype="0" conaffinity="0" group="2" density="0" />'
    )


def build_xml(
    joints: dict[str, JointSpec],
    body_to_mesh: dict[str, str],
    mesh_name_to_file: dict[str, str],
    include_visual_mesh: bool,
) -> str:
    missing = [n for n in REVOLUTE_ORDER if n not in joints]
    if missing:
        raise ValueError(f"Missing required revolute joints in URDF: {missing}")

    lines: list[str] = []
    lines.append('<mujoco model="wolf">')
    if include_visual_mesh:
        lines.append(
            f'  <compiler angle="radian" autolimits="true" inertiafromgeom="true" meshdir="{MESHDIR_REL}" />'
        )
    else:
        lines.append('  <compiler angle="radian" autolimits="true" inertiafromgeom="true" />')
    lines.append('  <option iterations="2" ls_iterations="5" gravity="0 0 -9.81">')
    lines.append('    <flag eulerdamp="disable" />')
    lines.append("  </option>")
    lines.append("")
    lines.append("  <default>")
    lines.append('    <joint damping="3.0" armature="0.05" />')
    lines.append('    <geom friction="0.8 0.02 0.01" margin="0.001" condim="1" contype="0" conaffinity="0" />')
    lines.append('    <motor ctrllimited="true" />')
    lines.append('    <default class="foot">')
    lines.append('      <geom type="sphere" size="0.022" mass="0.05" contype="1" conaffinity="1" />')
    lines.append("    </default>")
    lines.append("  </default>")
    lines.append("")
    if include_visual_mesh:
        lines.append("  <asset>")
        for mesh_name, mesh_file in sorted(mesh_name_to_file.items()):
            lines.append(f'    <mesh name="{mesh_name}" file="{mesh_file}" />')
        lines.append("  </asset>")
    lines.append("")
    lines.append("  <worldbody>")
    lines.append('    <body name="base_link" pos="0 0 0.80">')
    lines.append('      <camera name="track" pos="0.9 -1.4 0.85" mode="trackcom" />')
    lines.append("      <freejoint />")
    lines.append('      <geom type="box" size="0.21 0.065 0.05" mass="13.055" rgba="0.2 0.2 0.2 1" />')
    if include_visual_mesh:
        _append_visual_if_exists(lines, level=3, body_name="base_link", body_to_mesh=body_to_mesh)
    lines.append('      <site name="imu" pos="0 0 0.03" size="0.01" />')
    for leg in LEG_LAYOUT:
        lat = 0.06 * float(leg["lat_sign"])
        lines.append(f'      <body name="{leg["hip_body"]}" pos="{leg["hip_pos"]}">')
        lines.append(
            f'        <joint name="{leg["haa"]}" axis="1 0 0" range="{_joint_range(joints, leg["haa"])}" />'
        )
        lines.append('        <geom type="capsule" fromto="0 0 0 0 0 -0.06" size="0.016" mass="0.35" />')
        if include_visual_mesh:
            _append_visual_if_exists(lines, level=4, body_name=str(leg["hip_body"]), body_to_mesh=body_to_mesh)
        lines.append(
            f'        <body name="{leg["thigh_body"]}" pos="0 {lat:.6f} 0">'
        )
        lines.append(
            f'          <joint name="{leg["hfe"]}" axis="0 1 0" range="{_joint_range(joints, leg["hfe"])}" />'
        )
        lines.append('          <geom type="capsule" fromto="0 0 0 0 0 -0.19" size="0.017" mass="0.45" />')
        if include_visual_mesh:
            _append_visual_if_exists(lines, level=5, body_name=str(leg["thigh_body"]), body_to_mesh=body_to_mesh)
        lines.append(f'          <body name="{leg["shank_body"]}" pos="0 0 -0.19">')
        lines.append(
            f'            <joint name="{leg["kfe"]}" axis="0 1 0" range="{_joint_range(joints, leg["kfe"])}" />'
        )
        lines.append('            <geom type="capsule" fromto="0 0 0 0 0 -0.17" size="0.015" mass="0.30" />')
        if include_visual_mesh:
            _append_visual_if_exists(lines, level=6, body_name=str(leg["shank_body"]), body_to_mesh=body_to_mesh)
        if leg["afe"] is None:
            lines.append(f'            <body name="{leg["foot_body"]}" pos="0 0 -0.17">')
            lines.append(f'              <geom class="foot" name="{leg["foot_body"]}_contact" />')
            if include_visual_mesh:
                _append_visual_if_exists(lines, level=7, body_name=str(leg["foot_body"]), body_to_mesh=body_to_mesh)
            lines.append(f'              <site name="{leg["site"]}" pos="0 0 0" size="0.01" />')
            lines.append("            </body>")
        else:
            lines.append(f'            <body name="{leg["ankle_body"]}" pos="0 0 -0.17">')
            lines.append(
                f'              <joint name="{leg["afe"]}" axis="0 1 0" range="{_joint_range(joints, leg["afe"])}" />'
            )
            lines.append('              <geom type="capsule" fromto="0 0 0 0 0 -0.08" size="0.014" mass="0.15" />')
            if include_visual_mesh:
                _append_visual_if_exists(lines, level=7, body_name=str(leg["ankle_body"]), body_to_mesh=body_to_mesh)
            lines.append(f'              <body name="{leg["foot_body"]}" pos="0 0 -0.08">')
            lines.append(f'                <geom class="foot" name="{leg["foot_body"]}_contact" />')
            if include_visual_mesh:
                _append_visual_if_exists(lines, level=8, body_name=str(leg["foot_body"]), body_to_mesh=body_to_mesh)
            lines.append(f'                <site name="{leg["site"]}" pos="0 0 0" size="0.01" />')
            lines.append("              </body>")
            lines.append("            </body>")
        lines.append("          </body>")
        lines.append("        </body>")
        lines.append("      </body>")

    lines.append("    </body>")
    lines.append("  </worldbody>")
    lines.append("")
    lines.append("  <actuator>")
    for joint_name in REVOLUTE_ORDER:
        spec = joints[joint_name]
        effort = float(spec.effort if spec.effort is not None else 120.0)
        lines.append(
            f'    <motor name="{joint_name}_motor" joint="{joint_name}" ctrlrange="{-effort} {effort}" />'
        )
    lines.append("  </actuator>")
    lines.append("")
    qvals = " ".join(f"{WOLF_STANDING_Q[name]:.6f}" for name in REVOLUTE_ORDER)
    lines.append("  <keyframe>")
    lines.append(
        f'    <key name="home" qpos="0 0 0.80 1 0 0 0 {qvals}" />'
    )
    lines.append("  </keyframe>")
    lines.append("</mujoco>")
    lines.append("")
    return "\n".join(lines)


def write_scene_xml(path: Path) -> None:
    path.write_text(
        """<mujoco model="wolf scene">
  <include file="mjx_wolf_force.xml"/>
  <statistic center="0 0 0.25" extent="1.2"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="-130" elevation="-20"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>
  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane" contype="1" conaffinity="1"/>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )


def maybe_smoke_check(model_path: Path, check_mjx: bool) -> None:
    try:
        import mujoco
    except ImportError:
        print("Skip MuJoCo smoke check (mujoco not installed).")
        return

    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    print(f"MuJoCo OK: nq={model.nq}, nv={model.nv}, nu={model.nu}")

    if check_mjx:
        try:
            from brax.io import mjcf
            from mujoco import mjx
        except ImportError:
            print("Skip MJX smoke check (brax/mjx not installed).")
            return
        system = mjcf.load(model_path)
        mjx.put_model(system.mj_model)
        print("MJX OK.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--out-model", type=Path, default=OUT_MODEL)
    parser.add_argument("--out-scene", type=Path, default=OUT_SCENE)
    parser.add_argument("--skip-check", action="store_true")
    parser.add_argument("--check-mjx", action="store_true")
    parser.add_argument(
        "--use-visual-mesh",
        action="store_true",
        help="Enable STL visual meshes from URDF (may fail on ASCII STL).",
    )
    args = parser.parse_args()

    if not args.urdf.exists():
        raise FileNotFoundError(f"Wolf URDF not found: {args.urdf}")

    joints = parse_urdf(args.urdf)
    body_to_mesh, mesh_name_to_file = parse_visual_meshes(args.urdf)
    xml = build_xml(
        joints,
        body_to_mesh,
        mesh_name_to_file,
        include_visual_mesh=args.use_visual_mesh,
    )

    args.out_model.parent.mkdir(parents=True, exist_ok=True)
    args.out_model.write_text(xml, encoding="utf-8")
    write_scene_xml(args.out_scene)
    print(f"Wrote model: {args.out_model}")
    print(f"Wrote scene: {args.out_scene}")

    if not args.skip_check:
        maybe_smoke_check(args.out_model, check_mjx=args.check_mjx)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Post-process URDF2MJCF output for DIAL-MPC Wolf env compatibility."""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path


EFFORT_BY_JOINT = {
    "HAA_front_left_joint": 120.0,
    "HFE_front_left_joint": 120.0,
    "KFE_front_left_joint": 300.0,
    "HAA_front_right_joint": 120.0,
    "HFE_front_right_joint": 120.0,
    "KFE_front_right_joint": 300.0,
    "HAA_back_left_joint": 120.0,
    "HFE_back_left_joint": 120.0,
    "KFE_back_left_joint": 300.0,
    "AFE_back_left_joint": 60.0,
    "HAA_back_right_joint": 120.0,
    "HFE_back_right_joint": 120.0,
    "KFE_back_right_joint": 300.0,
    "AFE_back_right_joint": 60.0,
}

FOOT_SITE_BY_BODY = {
    "Foot_front_left_link": "FL_foot",
    "Foot_front_right_link": "FR_foot",
    "Foot_back_left_link": "BL_foot",
    "Foot_back_right_link": "BR_foot",
}


REPO_ROOT = Path(__file__).resolve().parents[6]
WOLF_URDF = REPO_ROOT / "URDF/Wolf/urdf/Wolf.urdf"
WOLF_MESH_DIR = REPO_ROOT / "URDF/Wolf/meshes"


def _remove_duplicate_inertials(root: ET.Element) -> int:
    removed = 0
    for body in root.findall(".//body"):
        inertials = body.findall("inertial")
        for elem in inertials[1:]:
            body.remove(elem)
            removed += 1
    return removed


def _remove_all_inertials(root: ET.Element) -> int:
    removed = 0
    for body in root.findall(".//body"):
        for inertial in list(body.findall("inertial")):
            body.remove(inertial)
            removed += 1
    return removed


def _patch_motor_ctrlrange(root: ET.Element) -> int:
    patched = 0
    for motor in root.findall(".//actuator/motor"):
        joint = motor.attrib.get("joint", "")
        effort = EFFORT_BY_JOINT.get(joint)
        if effort is None:
            continue
        motor.set("ctrlrange", f"{-effort} {effort}")
        motor.set("ctrllimited", "true")
        patched += 1
    return patched


def _patch_joint_dynamics(root: ET.Element) -> int:
    patched = 0
    for joint in root.findall(".//joint"):
        if joint.attrib.get("type", "hinge") != "hinge":
            continue
        joint.set("damping", "2.0")
        joint.set("armature", "0.05")
        patched += 1
    return patched


def _ensure_foot_sites(root: ET.Element) -> int:
    added = 0
    for body_name, site_name in FOOT_SITE_BY_BODY.items():
        body = root.find(f".//body[@name='{body_name}']")
        if body is None:
            continue
        if body.find(f"./site[@name='{site_name}']") is None:
            ET.SubElement(body, "site", {"name": site_name, "pos": "0 0 0", "size": "0.01"})
            added += 1
    return added


def _primitive_specs_for_body(body_name: str) -> list[dict[str, str]]:
    """MJX-friendly sphere collisions: torso 3 spheres, one sphere per link."""
    if body_name == "base_link":
        return [
            {"size": "0.09", "pos": "0 0 0", "suffix": "center"},
            {"size": "0.08", "pos": "0.28 0 0", "suffix": "front"},
            {"size": "0.08", "pos": "-0.28 0 0", "suffix": "rear"},
        ]
    if "Hip_" in body_name:
        return [{"size": "0.03", "pos": "0 0 -0.05", "suffix": "mid"}]
    if "Thigh_" in body_name:
        return [{"size": "0.028", "pos": "0 0 -0.10", "suffix": "mid"}]
    if "Shank_" in body_name:
        return [{"size": "0.022", "pos": "0 0 -0.09", "suffix": "mid"}]
    if "Ankle_" in body_name:
        return [{"size": "0.018", "pos": "0 0 -0.05", "suffix": "mid"}]
    if "Foot_" in body_name:
        return [{"size": "0.028", "pos": "0 0 0", "suffix": "contact", "foot": "1"}]
    return [{"size": "0.03", "pos": "0 0 0", "suffix": "mid"}]


def _apply_sphere_collision_geom(geom: ET.Element, spec: dict[str, str]) -> None:
    geom.attrib.pop("mesh", None)
    geom.attrib.pop("fromto", None)
    geom.set("class", "collision")
    geom.set("contype", "0")
    geom.set("conaffinity", "1")
    geom.set("group", "3")
    geom.set("type", "sphere")
    geom.set("size", spec["size"])
    geom.set("pos", spec["pos"])
    if spec.get("foot"):
        geom.set("condim", "3")
        geom.set("friction", "0.7 0.02 0.01")
    else:
        geom.set("condim", "1")
        geom.set("friction", "0.6 0.02 0.01")


def _read_visual_mesh_by_link_from_urdf() -> dict[str, str]:
    if not WOLF_URDF.exists():
        return {}
    urdf_root = ET.parse(WOLF_URDF).getroot()
    mesh_by_link: dict[str, str] = {}
    for link in urdf_root.findall("./link"):
        link_name = link.attrib.get("name", "")
        visual_mesh = link.find("./visual/geometry/mesh")
        if visual_mesh is None:
            continue
        filename = visual_mesh.attrib.get("filename", "")
        if not filename:
            continue
        mesh_by_link[link_name] = Path(filename).name
    return mesh_by_link


def _ensure_asset_mesh(root: ET.Element, mesh_name: str, mesh_file: str) -> None:
    asset = root.find("./asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    if asset.find(f"./mesh[@name='{mesh_name}']") is None:
        ET.SubElement(asset, "mesh", {"name": mesh_name, "file": mesh_file})


def _is_collision_geom(geom: ET.Element) -> bool:
    name = geom.attrib.get("name", "")
    if "_visual_" in name:
        return False
    if "_collision_" in name or name.endswith("_collision"):
        return True
    return geom.attrib.get("class") == "collision" and geom.attrib.get("type") != "mesh"


def _ensure_visual_mesh_geom(
    body: ET.Element,
    body_name: str,
    collision_geom: ET.Element,
    root: ET.Element,
    visual_mesh_source: str,
    urdf_visual_mesh: dict[str, str],
) -> None:
    name = collision_geom.attrib.get("name", "")
    mesh = collision_geom.attrib.get("mesh")
    if mesh is None:
        return
    visual_name = name.replace("_collision_", "_visual_")
    if body.find(f"./geom[@name='{visual_name}']") is not None:
        return
    visual_mesh_basename = urdf_visual_mesh.get(body_name)
    if (
        visual_mesh_source == "original"
        and visual_mesh_basename is not None
        and (WOLF_MESH_DIR / visual_mesh_basename).exists()
    ):
        visual_mesh_name = f"{body_name}_visual_orig"
        visual_mesh_file = f"../../../../../../URDF/Wolf/meshes/{visual_mesh_basename}"
        _ensure_asset_mesh(root, visual_mesh_name, visual_mesh_file)
    else:
        visual_mesh_name = mesh
    visual_geom = ET.Element(
        "geom",
        {
            "name": visual_name,
            "type": "mesh",
            "mesh": visual_mesh_name,
            "contype": "0",
            "conaffinity": "0",
            "group": "2",
        },
    )
    geom_idx = list(body).index(collision_geom)
    body.insert(geom_idx, visual_geom)


def _convert_collision_to_spheres(root: ET.Element, visual_mesh_source: str) -> int:
    """Replace all collision geoms with MJX-friendly spheres (body: 3, one per link)."""
    converted = 0
    urdf_visual_mesh = _read_visual_mesh_by_link_from_urdf()
    for body in root.findall(".//body"):
        body_name = body.attrib.get("name", "")
        collision_geoms = [g for g in body.findall("geom") if _is_collision_geom(g)]
        if not collision_geoms:
            continue

        primary = collision_geoms[0]
        _ensure_visual_mesh_geom(
            body, body_name, primary, root, visual_mesh_source, urdf_visual_mesh
        )

        specs = _primitive_specs_for_body(body_name)
        if not specs:
            for geom in collision_geoms:
                body.remove(geom)
            continue
        base_collision_name = primary.attrib.get("name", f"{body_name}_collision")
        for suffix in ("_center", "_front", "_rear", "_mid", "_contact"):
            if base_collision_name.endswith(suffix):
                base_collision_name = base_collision_name[: -len(suffix)]
                break

        _apply_sphere_collision_geom(primary, specs[0])
        primary.set("name", f"{base_collision_name}_{specs[0]['suffix']}")

        for extra in collision_geoms[1:]:
            body.remove(extra)

        geom_idx = list(body).index(primary)
        for idx, extra_spec in enumerate(specs[1:], start=1):
            extra_geom = ET.Element(
                "geom",
                {"name": f"{base_collision_name}_{extra_spec['suffix']}"},
            )
            _apply_sphere_collision_geom(extra_geom, extra_spec)
            body.insert(geom_idx + idx, extra_geom)

        converted += len(specs)
    return converted


def _apply_mjx_solver_option(root: ET.Element) -> bool:
    """Match Go2 MJX settings: light solver + no euler damping."""
    for option in root.findall("option"):
        root.remove(option)
    option = ET.Element(
        "option",
        {
            "iterations": "2",
            "ls_iterations": "5",
            "gravity": "0 0 -9.81",
        },
    )
    ET.SubElement(option, "flag", {"eulerdamp": "disable"})
    insert_at = 0
    for idx, child in enumerate(root):
        if child.tag == "compiler":
            insert_at = idx + 1
            break
        if child.tag in ("default", "option"):
            insert_at = idx + 1
    root.insert(insert_at, option)
    return True


def _write_scene(scene_path: Path, model_name: str) -> None:
    scene_path.write_text(
        f"""<mujoco model="wolf urdf2mjcf scene">
  <include file="{model_name}"/>
  <statistic center="0 0 0.25" extent="1.2"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="-130" elevation="-20"/>
  </visual>
</mujoco>
""",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene-output", type=Path, required=True)
    parser.add_argument(
        "--visual-mesh-source",
        choices=("convex", "original"),
        default="convex",
        help="visual mesh source: convex (stable default) or original URDF STL",
    )
    args = parser.parse_args()

    tree = ET.parse(args.input)
    root = tree.getroot()

    removed = _remove_duplicate_inertials(root)
    removed_all = _remove_all_inertials(root)
    patched = _patch_motor_ctrlrange(root)
    patched_joints = _patch_joint_dynamics(root)
    added_sites = _ensure_foot_sites(root)
    converted_collision = _convert_collision_to_spheres(root, args.visual_mesh_source)
    applied_mjx_option = _apply_mjx_solver_option(root)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tree.write(args.output, encoding="utf-8", xml_declaration=False)
    _write_scene(args.scene_output, args.output.name)

    print(f"Wrote patched model: {args.output}")
    print(f"Wrote scene: {args.scene_output}")
    print(f"Removed duplicate inertials: {removed}")
    print(f"Removed all inertials: {removed_all}")
    print(f"Patched motor ctrlrange: {patched}")
    print(f"Patched joint damping/armature: {patched_joints}")
    print(f"Added foot sites: {added_sites}")
    print(f"Converted mesh collision geoms: {converted_collision}")
    print(f"Applied MJX solver option: {applied_mjx_option}")


if __name__ == "__main__":
    main()

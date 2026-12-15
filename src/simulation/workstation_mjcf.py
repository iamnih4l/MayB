"""Builds the collaborative workstation MuJoCo MJCF model around Franka Emika Panda."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from src.common.config import PROJECT_ROOT

PANDA_DIR = PROJECT_ROOT / "models" / "robots" / "franka_emika_panda"
PANDA_XML_PATH = PANDA_DIR / "panda.xml"
GENERATED_SCENE_PATH = PROJECT_ROOT / "models" / "robots" / "mayb_workstation_generated.xml"


def _sub(parent: ET.Element, tag: str, **attrib: str) -> ET.Element:
    return ET.SubElement(parent, tag, attrib)


def build_workstation_xml(output_path: Path | None = None) -> Path:
    """Compile a self-contained MuJoCo XML integrating Panda, table, objects, and human avatar."""
    if not PANDA_XML_PATH.exists():
        raise FileNotFoundError(f"Missing vendored Franka Panda MJCF at {PANDA_XML_PATH}")

    tree = ET.parse(PANDA_XML_PATH)
    root = tree.getroot()
    root.set("model", "mayb_workstation")

    compiler = root.find("compiler")
    if compiler is not None:
        compiler.set("meshdir", str((PANDA_DIR / "assets").resolve()))
        compiler.set("autolimits", "true")

    option = root.find("option")
    if option is None:
        option = _sub(root, "option")
    option.set("timestep", "0.0025")
    option.set("gravity", "0 0 -9.81")
    option.set("integrator", "implicitfast")
    option.set("cone", "elliptic")
    option.set("impratio", "10")

    # Remove default keyframe that has mismatched nq once freejoint objects are added
    for kf in list(root.findall("keyframe")):
        root.remove(kf)

    asset = root.find("asset")
    assert asset is not None
    _sub(asset, "texture", name="grid_tex", type="2d", builtin="checker", rgb1="0.11 0.13 0.16", rgb2="0.14 0.16 0.20", width="512", height="512")
    _sub(asset, "material", name="floor_mat", texture="grid_tex", texrepeat="8 8", reflectance="0.1")
    _sub(asset, "material", name="table_mat", rgba="0.19 0.22 0.27 1", specular="0.3", shininess="0.2")
    _sub(asset, "material", name="red_comp_mat", rgba="0.86 0.22 0.22 1", specular="0.4", shininess="0.35")
    _sub(asset, "material", name="blue_comp_mat", rgba="0.18 0.50 0.92 1", specular="0.4", shininess="0.35")
    _sub(asset, "material", name="tool_handle_mat", rgba="0.92 0.62 0.12 1", specular="0.4", shininess="0.35")
    _sub(asset, "material", name="steel_mat", rgba="0.72 0.76 0.80 1", specular="0.7", shininess="0.5")
    _sub(asset, "material", name="container_mat", rgba="0.28 0.32 0.38 1")
    _sub(asset, "material", name="platform_mat", rgba="0.16 0.40 0.36 1")
    _sub(asset, "material", name="human_torso_mat", rgba="0.26 0.35 0.48 1")
    _sub(asset, "material", name="human_limb_mat", rgba="0.76 0.62 0.52 1")

    worldbody = root.find("worldbody")
    assert worldbody is not None

    # Mount Franka link0 atop the robot pedestal (z=0.42 m)
    link0 = worldbody.find("body[@name='link0']")
    if link0 is not None:
        link0.set("pos", "0.0 0.0 0.42")

    # Add end-effector Tool Center Point (TCP) site between Panda fingertips
    hand_body = root.find(".//body[@name='hand']")
    if hand_body is not None:
        _sub(hand_body, "site", name="ee_tcp", pos="0 0 0.102", size="0.008", rgba="0.1 0.85 0.95 0.85")

    # Floor, camera, lights, and collaborative workstation table
    _sub(worldbody, "geom", name="floor", type="plane", size="3 3 0.1", material="floor_mat", contype="1", conaffinity="1")
    _sub(worldbody, "camera", name="overview_cam", pos="1.55 -1.35 1.45", xyaxes="0.65 0.76 0.0 -0.38 0.33 0.86")
    _sub(worldbody, "light", name="fill_light", pos="0.8 -0.8 2.2", dir="-0.3 0.3 -1.0", diffuse="0.75 0.75 0.8")

    table = _sub(worldbody, "body", name="workstation_table", pos="0.48 0.0 0.21")
    _sub(
        table,
        "geom",
        name="table_top",
        type="box",
        size="0.46 0.58 0.21",
        material="table_mat",
        friction="0.9 0.02 0.002",
        contype="1",
        conaffinity="1",
    )
    # Non-colliding zone indicators on tabletop
    _sub(worldbody, "site", name="handover_zone_site", pos="0.48 0.0 0.422", size="0.08 0.08 0.002", type="cylinder", rgba="0.2 0.75 0.55 0.35")
    _sub(worldbody, "site", name="robot_zone_site", pos="0.34 0.0 0.422", size="0.20 0.42 0.001", type="box", rgba="0.2 0.5 0.9 0.12")

    # Static workstation fixtures (tool_container and assembly_platform)
    container = _sub(worldbody, "body", name="tool_container", pos="0.36 -0.34 0.445")
    _sub(container, "geom", name="tool_container_base", type="box", size="0.07 0.09 0.025", material="container_mat", contype="1", conaffinity="1")

    platform = _sub(worldbody, "body", name="assembly_platform", pos="0.74 0.0 0.435")
    _sub(platform, "geom", name="assembly_platform_base", type="box", size="0.09 0.11 0.015", material="platform_mat", contype="1", conaffinity="1")

    # Graspable dynamic rigid bodies (freejoint + tuned contact friction for Panda parallel fingers)
    red_comp = _sub(worldbody, "body", name="red_component", pos="0.34 0.24 0.448")
    _sub(red_comp, "freejoint", name="red_component_joint")
    _sub(red_comp, "inertial", pos="0 0 0", mass="0.14", diaginertia="0.00012 0.00012 0.00012")
    _sub(
        red_comp,
        "geom",
        name="red_component_geom",
        type="box",
        size="0.020 0.020 0.026",
        material="red_comp_mat",
        friction="1.6 0.04 0.004",
        solref="0.008 1",
        solimp="0.95 0.99 0.001",
        condim="4",
        contype="1",
        conaffinity="1",
    )

    blue_comp = _sub(worldbody, "body", name="blue_component", pos="0.38 0.32 0.448")
    _sub(blue_comp, "freejoint", name="blue_component_joint")
    _sub(blue_comp, "inertial", pos="0 0 0", mass="0.14", diaginertia="0.00012 0.00012 0.00012")
    _sub(
        blue_comp,
        "geom",
        name="blue_component_geom",
        type="box",
        size="0.020 0.020 0.026",
        material="blue_comp_mat",
        friction="1.6 0.04 0.004",
        solref="0.008 1",
        solimp="0.95 0.99 0.001",
        condim="4",
        contype="1",
        conaffinity="1",
    )

    screwdriver = _sub(worldbody, "body", name="screwdriver", pos="0.42 -0.24 0.444")
    _sub(screwdriver, "freejoint", name="screwdriver_joint")
    _sub(screwdriver, "inertial", pos="0 0 0", mass="0.12", diaginertia="0.00015 0.00015 0.00005")
    _sub(
        screwdriver,
        "geom",
        name="screwdriver_handle",
        type="box",
        size="0.016 0.050 0.022",
        material="tool_handle_mat",
        friction="1.6 0.04 0.004",
        solref="0.008 1",
        solimp="0.95 0.99 0.001",
        condim="4",
        contype="1",
        conaffinity="1",
    )
    _sub(
        screwdriver,
        "geom",
        name="screwdriver_shaft",
        type="capsule",
        fromto="0 -0.05 0 0 -0.105 0",
        size="0.005",
        material="steel_mat",
        contype="0",
        conaffinity="0",
    )

    # Articulated Human Avatar mocap bodies for physics collision awareness & 3D rendering
    human_specs = [
        ("human_pelvis", "sphere", "0.09", "1.06 0.0 0.62", "human_torso_mat"),
        ("human_torso", "capsule", "0.10 0.14", "1.05 0.0 0.85", "human_torso_mat"),
        ("human_head", "sphere", "0.095", "1.04 0.0 1.06", "human_limb_mat"),
        ("human_r_upper_arm", "capsule", "0.042 0.13", "1.00 0.21 0.78", "human_limb_mat"),
        ("human_r_forearm", "capsule", "0.036 0.13", "0.92 0.22 0.70", "human_limb_mat"),
        ("human_r_hand", "sphere", "0.042", "0.88 0.22 0.68", "human_limb_mat"),
        ("human_l_upper_arm", "capsule", "0.042 0.13", "1.00 -0.21 0.78", "human_limb_mat"),
        ("human_l_forearm", "capsule", "0.036 0.13", "0.92 -0.22 0.70", "human_limb_mat"),
        ("human_l_hand", "sphere", "0.042", "0.88 -0.22 0.68", "human_limb_mat"),
    ]
    for b_name, g_type, g_size, pos_str, mat in human_specs:
        hb = _sub(worldbody, "body", name=b_name, mocap="true", pos=pos_str)
        _sub(hb, "geom", name=f"{b_name}_geom", type=g_type, size=g_size, material=mat, contype="2", conaffinity="1")

    out_path = output_path or GENERATED_SCENE_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path

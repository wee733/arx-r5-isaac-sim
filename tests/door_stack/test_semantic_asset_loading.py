"""Workcell bindings follow the declared USD package, including renamed prims."""

import json
from pathlib import Path
import shutil

import pytest
import yaml

from door_stack.sim.asset_loader import sensor_group_path, sensor_mount_path
from door_stack.sim.workcell_manifest import assemble_workcell, load_asset_manifest

Usd = pytest.importorskip("pxr.Usd")
ASSETS = Path(__file__).resolve().parents[2] / "assets"


@pytest.fixture
def alternative_workcell(tmp_path):
    catalog = tmp_path / "assets"
    package = catalog / "replacement_door"
    package.mkdir(parents=True)
    original = Usd.Stage.Open(str(ASSETS / "door/interface.usda"))
    # Flatten only in this fixture so NamespaceEditor can rename composed prims.
    stage = Usd.Stage.Open(original.Flatten())
    root = stage.GetDefaultPrim()
    editor = Usd.NamespaceEditor(stage)
    for old, actual in (("door_panel", "renamed_panel"), ("hinge_joint", "renamed_hinge")):
        assert editor.RenamePrim(root.GetPrimAtPath(old), actual)
        assert editor.ApplyEdits()
    assert stage.GetRootLayer().Export(str(package / "interface.usda"))
    raw = yaml.safe_load((ASSETS / "door/asset_spec.yaml").read_text())
    # Rename every declaration in the owner's copy, including attributes and relationships.
    raw = yaml.safe_load(yaml.safe_dump(raw).replace("door_panel", "renamed_panel").replace("hinge_joint", "renamed_hinge"))
    path = package / "asset_spec.yaml"
    path.write_text(yaml.safe_dump(raw))
    shutil.copytree(ASSETS / "arx_r5a", catalog / "my_arm")
    work = catalog / "workcells/fixed"
    shutil.copytree(ASSETS / "workcells/fixed", work)
    manifest = work / "manifest.json"
    data = json.loads(manifest.read_text())
    data["assets"]["robot"].update(spec_path="my_arm/asset_spec.yaml", instance_path="{ENV_REGEX_NS}/Manipulator")
    data["assets"]["door"].update(spec_path="replacement_door/asset_spec.yaml", instance_path="{ENV_REGEX_NS}/TestDoor")
    manifest.write_text(json.dumps(data))
    return catalog, manifest, path


def test_registered_workcell_uses_alternative_package_and_renamed_usd_roles(alternative_workcell):
    catalog, manifest, source = alternative_workcell
    result = assemble_workcell(manifest, catalog, "fixed")
    assert load_asset_manifest(manifest)["bindings"] == result["bindings"]
    door = result["bindings"]["door"]
    assert door["spec_path"] == str(source)
    assert door["instance_path"] == "{ENV_REGEX_NS}/TestDoor"
    assert door["bodies"]["panel"] == "renamed_panel" and door["joints"]["hinge"] == "renamed_hinge"
    robot = result["bindings"]["robot"]
    assert sensor_group_path(robot, "arm_bodies").startswith("{ENV_REGEX_NS}/Manipulator/")
    assert sensor_mount_path(result["camera"], robot) == "{ENV_REGEX_NS}/WristCamera"


@pytest.mark.parametrize("fault", ["missing_role", "dangling_joint", "wrong_body_type", "outside_package", "nonfinite_box"])
def test_invalid_semantic_binding_fails_before_simulation(alternative_workcell, fault):
    catalog, manifest, source = alternative_workcell
    raw = yaml.safe_load(source.read_text())
    if fault == "missing_role":
        del raw["semantics"]["joints"]["actuator"]
    elif fault == "dangling_joint":
        raw["semantics"]["joints"]["hinge"] = "missing_hinge"
    elif fault == "wrong_body_type":
        raw["semantics"]["contact_groups"]["panel_bodies"] = ["renamed_hinge"]
    elif fault == "outside_package":
        raw["semantics"]["joints"]["hinge"] = "/Door/renamed_hinge"
    else:
        raw["semantics"]["panel_box"]["half_size_m"][1] = float("nan")
    source.write_text(yaml.safe_dump(raw))
    with pytest.raises((KeyError, ValueError), match="actuator|missing_hinge|rigid body|instance-relative|collision box"):
        assemble_workcell(manifest, catalog, "fixed")


def test_floating_contact_groups_camera_and_fixed_reference_bind_from_manifests():
    cfg = assemble_workcell(ASSETS / "workcells/floating/manifest.json", ASSETS, "b2arx")
    robot = cfg["bindings"]["robot"]
    assert len(robot["joints"]["legs"]) == 12
    assert len(set(robot["contact_groups"]["feet"])) == 4
    assert len(set(robot["contact_groups"]["leg_bodies"])) == 24
    assert robot["contact_groups"]["arm_bodies"] == [robot["bodies"]["arm_mount"], *robot["contact_groups"]["arm_chain"]]
    assert sensor_mount_path(cfg["camera"], robot) == "{ENV_REGEX_NS}/R5a/R5a_link6/WristCamera"
    assert sensor_mount_path(cfg["ego_camera"], robot) == "{ENV_REGEX_NS}/R5a/b2_description/EgoCamera"
    fixed = cfg["bindings"]["reference_robot"]
    assert fixed["semantics"]["fixed_base"] and Path(fixed["planning"]["xrdf"]).is_file()

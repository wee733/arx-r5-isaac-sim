from pathlib import Path

import pytest
import yaml

from door_stack.contracts.asset_spec import AssetSpec


@pytest.mark.parametrize("name", ["door", "arx_r5a", "b2arx_robot", pytest.param("wurenyuan", marks=pytest.mark.isaac)])
def test_all_package_specs_resolve(name):
    spec = AssetSpec.load(Path("assets") / name / "asset_spec.yaml")
    assert spec.entry_usd.is_file()


def test_spec_rejects_missing_entry_before_sim_start(tmp_path):
    raw = yaml.safe_load(Path("assets/arx_r5a/asset_spec.yaml").read_text())
    del raw["asset"]["entry_usd"]
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(KeyError, match="entry_usd"):
        AssetSpec.load(path)


@pytest.mark.parametrize("name", ["../outside.usda", "/tmp/asset.usda", "https://example.invalid/a.usd"])
def test_asset_entry_is_package_relative(tmp_path, name):
    with pytest.raises(ValueError, match="package-relative"):
        AssetSpec.resolve_entry(tmp_path, name)


def test_missing_internal_reference_is_rejected(tmp_path):
    pytest.importorskip("pxr.Usd")
    from door_stack.sim.asset_loader import open_asset

    raw = yaml.safe_load(Path("assets/arx_r5a/asset_spec.yaml").read_text())
    path = tmp_path / "asset_spec.yaml"
    path.write_text(yaml.safe_dump(raw))
    (tmp_path / "interface.usda").write_text(
        '#usda 1.0\n(defaultPrim = "Asset")\ndef Xform "Asset" (references = </absent>) {}\n')
    with pytest.raises(ValueError, match="absent"):
        open_asset(AssetSpec.load(path))


def test_declared_actuator_requires_finite_positive_gains():
    pytest.importorskip("pxr.Usd")
    from pxr import Usd, UsdGeom, UsdPhysics
    from door_stack.sim.validate_asset import check_robot_drives

    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/R").GetPrim()
    joint = UsdPhysics.RevoluteJoint.Define(stage, "/R/arm").GetPrim()
    with pytest.raises(ValueError, match="missing positive-gain drive"):
        check_robot_drives(root, {"arm": ["arm"]}, [])
    check_robot_drives(root, {"fingers": ["arm"]}, ["arm"])
    with pytest.raises(ValueError, match="passive joint missing"):
        check_robot_drives(root, {"arm": ["arm"]}, ["wrong"])
    drive = UsdPhysics.DriveAPI.Apply(joint, "angular")
    drive.CreateStiffnessAttr(0.)
    drive.CreateDampingAttr(15.)
    with pytest.raises(ValueError, match="invalid active drive gain"):
        check_robot_drives(root, {"arm": ["arm"]}, [])
    drive.CreateStiffnessAttr(100.)
    drive.CreateDampingAttr(float("nan"))
    with pytest.raises(ValueError, match="invalid active drive gain"):
        check_robot_drives(root, {"arm": ["arm"]}, [])

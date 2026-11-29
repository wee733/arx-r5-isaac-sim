"""Ground, camera mounts and collision selection follow the physical workcell."""

import json
from pathlib import Path
import shutil

import pytest

from door_stack.sim import arx_planner, b2_planner
from door_stack.sim.workcell_manifest import assemble_workcell

Usd = pytest.importorskip("pxr.Usd")
from pxr import UsdGeom, UsdPhysics

ASSETS = Path(__file__).resolve().parents[2] / "assets"


def manifest_for_test(tmp_path, mode):
    directory = shutil.copytree(ASSETS / "workcells", tmp_path / "workcells")
    path = directory / mode / "manifest.json"
    return path, json.loads(path.read_text())


def resolve(path, raw):
    path.write_text(json.dumps(raw))
    return assemble_workcell(path, ASSETS, raw["embodiment"])["bindings"]


@pytest.mark.parametrize("fault", ["missing_venue", "overlap", "cloned_ground", "duplicate_camera", "bad_camera_name"])
def test_invalid_scene_binding_fails_at_workcell_load(tmp_path, fault):
    path, raw = manifest_for_test(tmp_path, "floating")
    if fault == "missing_venue":
        del raw["shared_venue_instance_path"]
    elif fault == "overlap":
        raw["shared_venue_instance_path"] = raw["assets"]["ground"]["instance_path"] + "/Venue"
    elif fault == "cloned_ground":
        raw["assets"]["ground"]["instance_path"] = "/World/envs/env_0/Floor"
    elif fault == "duplicate_camera":
        raw["camera"]["parent_frame"] = "environment"
        raw["overview_camera"]["prim_path"] = "{ENV_REGEX_NS}/" + raw["camera"]["instance_name"]
    else:
        raw["ego_camera"]["instance_name"] = "unexpected/nested"
    with pytest.raises((KeyError, ValueError), match="shared_venue_instance_path|disjoint|shared scene root|camera instance"):
        resolve(path, raw)


@pytest.mark.parametrize("mode", ["fixed", "floating"])
def test_native_collision_selection_keeps_camera_named_obstacles(tmp_path, mode):
    pytest.importorskip("curobo", reason="requires the AutoData delivery image with cuRobo")
    from autodata_interfaces.motion_planners.curobo.link_world import collision_paths

    path, raw = manifest_for_test(tmp_path, mode)
    ground = "/World/YardFloor"
    shared = "/World/Survey"
    raw["assets"]["ground"]["instance_path"] = ground
    raw["camera"].update(instance_name="Camera", parent_frame="environment")
    if mode == "floating":
        raw["shared_venue_instance_path"] = shared
    bindings = resolve(path, raw)
    if mode == "floating":
        cfg = b2_planner.planner_profile(bindings, shared_venue=True)
        assert cfg.shared_collision_roots == [ground, shared]
    else:
        cfg = arx_planner.planner_profile(bindings, shared_collision_roots=[shared])
        assert cfg.shared_collision_roots == [shared]
    assert cfg.linkwise_sync
    env = "/World/envs/env_0"
    stage = Usd.Stage.CreateInMemory()
    cameras = [path.replace("{ENV_REGEX_NS}", env) for path in bindings["cameras"].values()]
    for path in cameras:
        UsdGeom.Camera.Define(stage, path)
    assert cameras[0] == env + "/Camera"
    # A physical housing, same-prefix neighbors and shared names are obstacles.
    obstacles = {env + "/Camera/Housing", env + "/CameraExtra", env + "/EgoCameraExtra",
                 shared + "/Camera", shared + "/EgoCamera", shared + "/WristCamera", shared + "/OverviewCamera"}
    ground_shape = bindings["ground"]["collision_path"]
    for path in [*obstacles, ground_shape]:
        UsdPhysics.CollisionAPI.Apply(UsdGeom.Cube.Define(stage, path).GetPrim())
    if mode == "floating":
        obstacles.add(ground_shape)
    selected = collision_paths(stage, [env, *cfg.shared_collision_roots], cfg.world_ignore_substrings)
    assert set(selected) == obstacles
    assert set(selected).isdisjoint(cameras)

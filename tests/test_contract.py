import numpy as np
import pytest
from pxr import Usd

from door_sim.assets.workcell import load_workcell
from door_sim.env.contract import ik_joint_target, state
from door_sim.eval.ensemble import TemporalEnsemble
from door_sim.eval.score import FIELDS, score
from door_sim.rpc.policy import observation, validate_chunk


def test_asset_composition():
    _, manifest = load_workcell()
    for entry in manifest["assets"].values():
        stage = Usd.Stage.Open(entry["usd"])
        assert stage.GetDefaultPrim() and not stage.GetCompositionErrors()


def test_observation_and_binary_ensemble():
    q = np.arange(7, dtype="f4")
    eef = np.arange(6, dtype="f4")
    np.testing.assert_array_equal(state(q, q, eef), np.r_[q, np.zeros(7), eef])
    np.testing.assert_array_equal(state(q, q-1, eef)[7:14], -np.ones(7))
    ensemble = TemporalEnsemble()
    old = np.zeros((2, 7))
    new = np.ones((2, 7))
    assert ensemble.action(old)[6] == 0.
    blended = ensemble.action(new)
    assert blended[0] == pytest.approx(np.exp(-.01) / (1 + np.exp(-.01)))
    assert blended[6] == 0.
    assert ensemble.action(new)[6] == pytest.approx(.028)


def test_ingress_errors():
    rgb = np.zeros((480, 640, 3), dtype="u1")
    request = dict(timestamp=1., state=np.zeros(20), wrist_rgb=rgb, ego_rgb=rgb)
    with pytest.raises(KeyError):
        observation({"timestamp": 1.}, 0.)
    with pytest.raises(ValueError, match="stale"):
        observation(request, 1.)
    with pytest.raises(FloatingPointError):
        observation(dict(request, state=np.full(20, np.nan)), 0.)
    with pytest.raises(FloatingPointError):
        validate_chunk(np.full((16, 7), np.nan))


def test_drive_lead_uses_measured_joint():
    measured = np.array([.4, -.2, .8])
    previous = np.array([.95, -.75, .86])
    ik = np.array([1.1, -1., .9])
    np.testing.assert_allclose(ik_joint_target(measured, previous, ik, .5, .18), [.58, -.38, .88])


@pytest.mark.parametrize('key, error', [('', KeyError), ('max_joint_lead_rad: .nan', ValueError)])
def test_invalid_drive_config_stops_before_scene(tmp_path, monkeypatch, key, error):
    from door_sim.assets import workcell
    config = tmp_path / 'configs/workcell'
    config.mkdir(parents=True)
    (config / 'fixed.yaml').write_text(f'manifest: unused.json\n{key}\n')
    monkeypatch.setattr(workcell, 'ROOT', tmp_path)
    with pytest.raises(error, match='max_joint_lead_rad'):
        load_workcell()


def test_threshold_and_hold():
    samples = np.zeros((120, len(FIELDS)))
    samples[:, 0] = 29.999
    samples[5:64, 0] = 30.
    samples[65:118, 0] = 30.
    assert not score(samples)["opened_door"]
    samples[64, 0] = 30.
    assert score(samples)["opened_door"]
    samples[64, 7] = 5.01
    stopped = score(samples)
    assert not stopped["opened_door"] and stopped["failure_stage"] == "joint_velocity"
    samples[-1, 1] = np.nan
    with pytest.raises(FloatingPointError):
        score(samples)


def test_missing_workcell_key_stops_startup(tmp_path, monkeypatch):
    from door_sim.assets import workcell
    config = tmp_path / "configs/workcell"
    config.mkdir(parents=True)
    (config / "fixed.yaml").write_text("{}\n")
    monkeypatch.setattr(workcell, "ROOT", tmp_path)
    with pytest.raises(KeyError, match="manifest"):
        load_workcell()


def test_planning_hand_covers_usd_collision_vertices():
    from pxr import UsdGeom, UsdPhysics
    from door_sim.datagen.hand_geometry import hand_spheres
    _, manifest = load_workcell()
    path = manifest["assets"]["robot"]["usd"]
    stage = Usd.Stage.Open(path)
    cache = UsdGeom.XformCache()
    for name, cover in hand_spheres(path).items():
        body = stage.GetDefaultPrim().GetChild(name)
        collider, = [p for p in Usd.PrimRange(body) if p.HasAPI(UsdPhysics.CollisionAPI)]
        mesh, = [UsdGeom.Mesh(p) for p in Usd.PrimRange(collider, Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh)]
        frame = np.asarray(cache.ComputeRelativeTransform(mesh.GetPrim(), body)[0]).T
        vertices = np.asarray(mesh.GetPointsAttr().Get()) @ frame[:3, :3].T + frame[:3, 3]
        centers = np.asarray([s["center"] for s in cover])
        radii = np.asarray([s["radius"] for s in cover])
        for part in np.array_split(vertices, 12):
            assert (np.linalg.norm(part[:, None, :]-centers, axis=2) <= radii+1e-9).any(axis=1).all()


def test_bounded_joint_timing_preserves_single_arc():
    from scipy.spatial.transform import Rotation
    from door_sim.datagen.retiming import hinge_arc, joint_speed_profile
    from door_sim.env.contract import matrices
    _, manifest = load_workcell()
    robot = manifest['assets']['robot']
    urdf = robot['directory'] / robot['semantics']['planning_files']['urdf']
    q = np.array([-.127550, 2.010890, 1.594466, .411263, -.392836, -.821048])
    twist = matrices(np.array([.47534254, -.05058974, .29799998]),
                     Rotation.from_quat([-.40302145, -.05484882, .12319247, .90520102]))
    center = np.array([.47299969, .66584039, 0.])
    progress = joint_speed_profile(urdf, q, twist, center)
    assert len(progress) == 120 and np.all(np.diff(np.r_[0., progress]) > 0)
    assert progress[-1] == pytest.approx(1.)
    arc = hinge_arc(twist, center, progress)
    np.testing.assert_allclose(np.linalg.norm(arc[:, :3, 3]-center, axis=1), np.linalg.norm(twist[:3, 3]-center))
    final_rotation = Rotation.from_matrix(arc[-1, :3, :3] @ twist[:3, :3].T)
    np.testing.assert_allclose(final_rotation.as_rotvec(degrees=True), [0., 0., -36.], atol=1e-9)

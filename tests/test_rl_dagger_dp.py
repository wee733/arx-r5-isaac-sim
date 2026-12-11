"""Positive and negative boundary tests for DR configs, PolicyRPC sessions, and Round 3 assets."""
import copy
import json
from pathlib import Path
import socket
import sys
import threading
import time

import numpy as np
import pytest
from pxr import Usd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from door_sim.assets.workcell import load_workcell
from door_sim.eval.eval_rollout import run_episode as run_nominal_episode
from door_sim.rpc.policy import Client, send
from experiments.act_dp_rl.dr import (
    BLIND_PATH, BLIND_SEED, FRICTION_BUCKETS, KNOB_FINISHES, NOMINAL, PANEL_LOOKS, PHYSICS_RANGES,
    UNSEEN_PATH, generate_trials, load_trials, physics_for_trial,
)
from experiments.act_dp_rl.eval_dr import run_episode
from experiments.act_dp_rl.rpc_session import serve_sessions


def test_frozen_dr_unseen_and_blind_match_generator_and_usd_variants():
    trials = load_trials(UNSEEN_PATH, randomize=True)
    assert trials == generate_trials()
    blind = load_trials(BLIND_PATH, randomize=True)
    assert blind == generate_trials(BLIND_SEED)
    assert len(trials) == 10 and len(blind) == 10
    assert not ({t["seed"] for t in trials} & {t["seed"] for t in blind})
    for trial in (*trials, *blind):
        phys = physics_for_trial(trial, randomize=True)
        assert len(phys) == len(PHYSICS_RANGES)
        assert physics_for_trial(trial, randomize=False) == NOMINAL

    _, manifest = load_workcell()
    door_stage = Usd.Stage.Open(manifest["assets"]["door"]["usd"])
    variants = door_stage.GetDefaultPrim().GetVariantSets()
    assert set(PANEL_LOOKS).issubset(set(variants.GetVariantSet("PanelLook").GetVariantNames()))
    assert set(KNOB_FINISHES).issubset(set(variants.GetVariantSet("KnobFinish").GetVariantNames()))


def test_dagger_scene_variant_selection_survives_python_optimize():
    import ast

    source = (ROOT / "experiments/act_dp_rl/dagger_scene.py").read_text()
    tree = ast.parse(source)
    # No SetSelection / SetVariantSelection call may live inside an Assert node (stripped by python -O).
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            for child in ast.walk(node):
                if isinstance(child, ast.Attribute) and child.attr in ("SetSelection", "SetVariantSelection"):
                    raise AssertionError(f"USD variant mutation {child.attr} inside assert")
    code = compile(source, "dagger_scene.py", "exec", optimize=1)
    names = set()
    stack = [code]
    while stack:
        obj = stack.pop()
        names.update(obj.co_names)
        stack.extend(c for c in obj.co_consts if hasattr(c, "co_names"))
    assert {"SetVariantSelection", "GetVariantSelection"}.issubset(names)


def test_robot_usd_physics_uses_force_drives_and_zero_initial_velocities():
    from pxr import UsdPhysics

    _, manifest = load_workcell()
    stage = Usd.Stage.Open(manifest["assets"]["robot"]["usd"])
    root = stage.GetDefaultPrim()
    for i in range(1, 7):
        joint = root.GetPrimAtPath(f"joints/joint{i}")
        drive = UsdPhysics.DriveAPI.Get(joint, "angular")
        assert drive.GetTypeAttr().Get() == "force"
        assert 0.0 < drive.GetMaxForceAttr().Get() <= 30.0
        assert joint.GetAttribute("physxJoint:maxJointVelocity").Get() > 100.0
    for i in range(1, 9):
        link = root.GetPrimAtPath(f"link{i}")
        assert tuple(link.GetAttribute("physics:velocity").Get()) == (0.0, 0.0, 0.0)
        assert tuple(link.GetAttribute("physics:angularVelocity").Get()) == (0.0, 0.0, 0.0)
        assert 0.0 < link.GetAttribute("physxRigidBody:maxDepenetrationVelocity").Get() <= 1.0
    for i in (7, 8):
        collider = root.GetPrimAtPath(f"link{i}/collisions/link{i}/node_STL_BINARY_")
        assert collider.GetAttribute("physxCollision:contactOffset").Get() >= 0.002


def test_eval_distinguishes_nonfinite_from_rpc_disconnect(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    nan_sock = Path("nan.sock")
    drop_sock = Path("drop.sock")

    def nan_session():
        def step(state, wrist, ego):
            return np.full((1, 7), np.nan, dtype=np.float32)

        return step

    server = threading.Thread(target=serve_sessions, args=(nan_sock, nan_session, "joint_pos"), daemon=True)
    server.start()

    def drop_server():
        with socket.socket(socket.AF_UNIX) as listener:
            listener.bind(str(drop_sock))
            listener.listen()
            for _ in range(2):
                conn, _ = listener.accept()
                with conn:
                    send(conn, action_space="joint_pos")
                    conn.recv(4096)

    dropper = threading.Thread(target=drop_server, daemon=True)
    dropper.start()
    for path in (nan_sock, drop_sock):
        for _ in range(100):
            if path.exists():
                break
            time.sleep(0.02)
        assert path.exists()

    class DummyCell:
        def variants(self, looks, finishes):
            pass

        def lighting(self, intensity, color, elevation, azimuth):
            pass

        def reset(self, seed, station):
            pass

        def reset_physics(self, values):
            pass

        def q(self):
            return np.zeros((1, 7), dtype=np.float32)

        def observe(self):
            rgb = np.zeros((1, 480, 640, 3), dtype=np.uint8)
            return dict(wrist_rgb=rgb, ego_rgb=rgb, q_meas=self.q(), state=np.zeros((1, 20), dtype=np.float32))

    trial = load_trials(BLIND_PATH, randomize=True)[0]
    nan_dr = run_episode(DummyCell(), trial, nan_sock, "joint_pos", tmp_path / "dr-nan")
    assert not nan_dr["opened_door"] and nan_dr["failure_stage"] == "nonfinite"
    drop_dr = run_episode(DummyCell(), trial, drop_sock, "joint_pos", tmp_path / "dr-drop")
    assert not drop_dr["opened_door"] and drop_dr["failure_stage"] == "rpc_disconnect"

    nan_nom = run_nominal_episode(DummyCell(), trial, nan_sock, "joint_pos", tmp_path / "nom-nan")
    assert not nan_nom["opened_door"] and nan_nom["failure_stage"] == "nonfinite"
    drop_nom = run_nominal_episode(DummyCell(), trial, drop_sock, "joint_pos", tmp_path / "nom-drop")
    assert not drop_nom["opened_door"] and drop_nom["failure_stage"] == "rpc_disconnect"


def test_dr_load_trials_fails_fast_on_missing_or_invalid_fields(tmp_path):
    valid = load_trials(UNSEEN_PATH, randomize=True)

    # Missing required DR key must crash with KeyError.
    missing = copy.deepcopy(valid)
    del missing[0]["handle_stiffness_scale"]
    path = tmp_path / "missing.json"
    path.write_text(json.dumps(missing))
    with pytest.raises(KeyError, match="handle_stiffness_scale"):
        load_trials(path, randomize=True)

    # NaN value must fail fast.
    nan_case = copy.deepcopy(valid)
    nan_case[0]["panel_mass_scale"] = float("nan")
    path.write_text(json.dumps(nan_case))
    with pytest.raises(ValueError, match="panel_mass_scale"):
        load_trials(path, randomize=True)

    # Friction value not in exact prebuilt buckets must fail fast.
    bad_friction = copy.deepcopy(valid)
    bad_friction[0]["friction_scale"] = 0.777
    assert 0.777 not in FRICTION_BUCKETS
    path.write_text(json.dumps(bad_friction))
    with pytest.raises(ValueError, match="bucket"):
        load_trials(path, randomize=True)

    # Unknown visual variant must fail fast.
    bad_look = copy.deepcopy(valid)
    bad_look[0]["panel_look"] = "neon_plastic"
    path.write_text(json.dumps(bad_look))
    with pytest.raises(ValueError, match="variant"):
        load_trials(path, randomize=True)

    # Out-of-bounds light color must fail fast.
    bad_light = copy.deepcopy(valid)
    bad_light[0]["light_color_rgb"] = [0.5, 0.9, 0.9]
    path.write_text(json.dumps(bad_light))
    with pytest.raises(ValueError, match="light_color_rgb"):
        load_trials(path, randomize=True)

    # Duplicate seed must fail fast.
    dup_seed = copy.deepcopy(valid)
    dup_seed[1]["seed"] = dup_seed[0]["seed"]
    path.write_text(json.dumps(dup_seed))
    with pytest.raises(ValueError, match="seed"):
        load_trials(path, randomize=True)


def test_rpc_session_isolates_connections_and_rejects_bad_ingress(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sock_path = Path("p.sock")
    created = []

    def make_session():
        state_box = {"calls": 0}
        created.append(state_box)

        def step(state, wrist, ego):
            state_box["calls"] += 1
            chunk = np.full((2, 7), float(state_box["calls"]), dtype=np.float32)
            chunk[:, 6] = 0.5
            return chunk

        return step

    server_thread = threading.Thread(
        target=serve_sessions, args=(sock_path, make_session, "joint_pos"), daemon=True
    )
    server_thread.start()
    for _ in range(100):
        if sock_path.exists():
            break
        time.sleep(0.02)
    assert sock_path.exists()

    rgb = np.zeros((1, 480, 640, 3), dtype=np.uint8)
    obs = dict(state=np.zeros((1, 20), dtype=np.float32), wrist_rgb=rgb, ego_rgb=rgb)

    # First connection increments call count 1 -> 2.
    c1 = Client(sock_path, "joint_pos")
    try:
        np.testing.assert_allclose(c1.infer(1.0, obs)[:, :6], 1.0)
        np.testing.assert_allclose(c1.infer(2.0, obs)[:, :6], 2.0)
    finally:
        c1.close()

    # Second connection gets a brand-new session starting back at call count 1.
    c2 = Client(sock_path, "joint_pos")
    try:
        np.testing.assert_allclose(c2.infer(1.0, obs)[:, :6], 1.0)
    finally:
        c2.close()

    # Bad ingress (unknown op and non-finite state) closes that client cleanly without killing the listener.
    with socket.socket(socket.AF_UNIX) as raw:
        raw.connect(str(sock_path))
        send(raw, op="bogus")
        raw.settimeout(1.0)
        assert raw.recv(1024)  # handshake received before server closes on unknown op

    c3 = Client(sock_path, "joint_pos")
    try:
        bad_obs = dict(obs, state=np.full((1, 20), np.nan, dtype=np.float32))
        with pytest.raises((EOFError, ConnectionError, FloatingPointError)):
            c3.infer(1.0, bad_obs)
    finally:
        try:
            c3.close()
        except OSError:
            pass

    # Server remains healthy for a clean connection afterwards.
    c4 = Client(sock_path, "joint_pos")
    try:
        np.testing.assert_allclose(c4.infer(1.0, obs)[:, :6], 1.0)
    finally:
        c4.close()

    assert [box["calls"] for box in created[:2]] == [2, 1]


def test_no_hardcoded_user_or_tmp_paths_in_experiment_sources():
    root = Path(__file__).resolve().parents[1]
    forbidden = ("/home/", "/tmp/")
    for folder in (root / "experiments/act_dp_rl", root / "tests"):
        for path in sorted(folder.glob("*.py")):
            if path.resolve() == Path(__file__).resolve():
                continue
            text = path.read_text()
            for token in forbidden:
                assert token not in text, f"hardcoded {token!r} found in {path}"

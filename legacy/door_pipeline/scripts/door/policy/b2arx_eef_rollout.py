"""Score a two-camera EEF policy or a positive-control replay in fresh B2ARX physics."""
import argparse
import json
import os
from multiprocessing.connection import Client
from pathlib import Path
import traceback

from isaaclab.app import AppLauncher


def run(args):
    import gymnasium as gym
    import numpy as np
    import omni.usd
    import torch
    from scipy.spatial.transform import Rotation
    from arx_door.autodata.b2arx_pose_codec import decode
    from arx_door.autodata.source import absolute_pose_actions
    from arx_door.envs.acceptance import acceptance_state, as_numpy
    from arx_door.envs.assets import load_asset_manifest
    from arx_door.envs.b2arx import build
    from arx_door.envs.b2arx_stability import Stability
    from arx_door.envs.physics import physics_material_bindings, physics_runtime_evidence, validate_physics_runtime
    from arx_door.envs.recorders import (_body_pose, _camera_clearance, _pose, camera_evidence,
        capture_pre_step, capture_joint_target_substep, capture_post_step, reset_recording)
    from arx_door.policy.simulation import VideoWriter

    manifest = load_asset_manifest(args.assets)
    env_id, cfg, kwargs = build(manifest, pose=args.pose)
    scanned = None
    if args.scanned_manifest:
        from b2arx_scanned_scene import configure
        scanned = configure(cfg, args.scanned_manifest, args.output)
    cfg.seed = args.seed
    env = gym.make(env_id, cfg=cfg, **kwargs).unwrapped
    writers = {}
    connection = None
    trace, sampled_actions = [], []
    flat_views = {key: {'count':0, 'first_frame':None} for key in ('wrist','ego')}
    result = dict(success=False, seed=args.seed, pose=args.pose, mode='policy' if args.socket else 'replay',
                  chunk_steps=args.chunk_steps, max_frames=args.max_frames)
    try:
        env.cfg.sim.render_interval = 1000000
        env.reset()
        reset_recording(env)
        stage = omni.usd.get_context().get_stage()
        if scanned:
            from b2arx_scanned_scene import activate
            result['scanned_scene'] = activate(env, stage, scanned)
        evidence = physics_runtime_evidence(stage, env.cfg.sim, str(env.sim.device), 'source_cpu',
            source_settings=manifest['source_settings'], original_bindings=physics_material_bindings(stage))
        validate_physics_runtime(evidence)
        result['physics'] = evidence
        if env.scene['robot'].is_fixed_base:
            raise ValueError('Expected a floating quadruped')
        def eef():
            return np.linalg.solve(_body_pose(env, 'robot', 'R5a')[0], _body_pose(env, 'robot', 'link6')[0])
        hold = absolute_pose_actions(eef()[None], np.array([.028]))
        standing = Stability(env)
        for index in range(120):
            env.step(torch.as_tensor(hold, device=env.device, dtype=torch.float32))
            if index == 60:
                standing.start()
            if index > 60:
                standing.observe(standing.snapshot())
        result['standing'] = standing.summary()
        if not result['standing']['accepted']:
            raise RuntimeError('Standing reset failed')
        for _ in range(8):
            env.sim.render()
        body = Stability(env)
        body.start()
        state = acceptance_state(env)
        update_scene = env.scene.update
        def monitor_update(*a, **kw):
            value = update_scene(*a, **kw)
            body.observe(body.snapshot())
            return value
        env.scene.update = monitor_update
        apply_action = env.action_manager.apply_action
        def record_action(*a, **kw):
            value = apply_action(*a, **kw)
            capture_joint_target_substep(env)
            return value
        env.action_manager.apply_action = record_action
        reference = np.load(args.replay) if args.replay else None
        if args.socket:
            connection = Client(args.socket, family='AF_UNIX')
        limit = len(reference['action']) if reference is not None else args.max_frames
        chunk = []
        min_ego = float('inf')
        accepted_streak = 0
        for frame in range(limit):
            _, obs = capture_pre_step(env)
            ee = eef()
            q = as_numpy(obs['joint_pos'])[0]
            numeric = np.r_[ee[:3, 3], Rotation.from_matrix(ee[:3, :3]).as_rotvec(),
                            q[6], q[:6]].astype(np.float32)
            images = {key: as_numpy(obs[f'{key}_rgb'])[0] for key in ('wrist', 'ego')}
            if not np.isfinite(numeric).all() or any(
                    image.shape != (480, 640, 3) or image.dtype != np.uint8 for image in images.values()):
                raise ValueError(f'Invalid online observation at frame {frame}')
            for key, image in images.items():
                if image.std() < 1:
                    view = flat_views[key]
                    if view['first_frame'] is None:
                        view['first_frame'] = frame
                    view['count'] += 1
            if not writers:
                for key, image in images.items():
                    writers[key] = VideoWriter(args.output / (key + '.mp4'), image.shape[1], image.shape[0])
            for key, image in images.items():
                writers[key].append(image)
            if frame == 0:
                from PIL import Image
                for key, image in images.items():
                    Image.fromarray(image).save(args.output / (key + '_initial.png'))
                result['first_state'] = numeric.tolist()
            if reference is not None:
                if frame == 0:
                    result['reset_state_difference'] = (numeric - reference['state'][0]).tolist()
                action = reference['action'][frame]
            else:
                if not len(chunk):
                    connection.send((images, numeric))
                    if not connection.poll(120):
                        raise TimeoutError('Policy inference timed out')
                    chunk = connection.recv()[:args.chunk_steps]
                action, chunk = chunk[0], chunk[1:]
            ego = env.scene.sensors['ego_camera']
            ego_pose = _pose(ego.data.pos_w, ego.data.quat_w_opengl)
            min_ego = min(min_ego, float(_camera_clearance(ego_pose, _body_pose(env, 'door', 'door_panel'))[0, 0]))
            outcome = env.step(torch.as_tensor(decode(action[None]), device=env.device))
            if any(bool(x[0]) for x in outcome[2:4]):
                raise RuntimeError('Unexpected environment termination or auto-reset')
            _, diag = capture_post_step(env)
            if body.count != (frame + 1) * 4:
                raise RuntimeError('120 Hz stability evidence incomplete')
            sampled_actions.append(action.copy())
            trace.append(np.r_[numeric, as_numpy(diag['door_joint_pos'])[0],
                  np.linalg.norm(as_numpy(diag['finger_contacts'])[0, :, 0], axis=-1)])
            physical_ok = bool(state.accepted()[0])
            accepted_streak = accepted_streak + 1 if physical_ok else 0
            if body.failures or state.max_arm[0] > 2 or state.min_clearance[0] < .01 or min_ego < .01 or state.first_loss[0] >= 0:
                break
            if connection and accepted_streak >= 30:
                break
        result.update(physical=state.summary(0), whole_body=body.summary(), minimum_ego_clearance_m=min_ego,
                      camera=camera_evidence(env, 0), accepted_streak=accepted_streak, frames=len(trace))
        result['success'] = bool(accepted_streak >= 30 and result['whole_body']['accepted'] and min_ego >= .01)
        np.savez_compressed(args.output / 'trace.npz', state_door_forces=trace, action=sampled_actions)
    except Exception:
        result['error'] = traceback.format_exc()
        if trace:
            result.update(frames=len(trace), physical=state.summary(0), whole_body=body.summary(),
                          minimum_ego_clearance_m=min_ego, accepted_streak=accepted_streak)
            np.savez_compressed(args.output / 'trace.npz', state_door_forces=trace, action=sampled_actions)
        raise
    finally:
        result['low_contrast_camera_frames'] = flat_views
        if connection:
            connection.close()
        video_errors = []
        for name, writer in writers.items():
            try:
                writer.close()
            except (OSError, RuntimeError) as error:
                video_errors.append(f'{name}: {error}')
        if video_errors:
            result['video_errors'] = video_errors
            result['success'] = False
        (args.output / 'result.json').write_text(json.dumps(result, indent=2))
        print('B2ARX result', result.get('frames'), result['success'], flush=True)
        env.close()
        if video_errors and 'error' not in result:
            raise RuntimeError('Video encoding failed: ' + ', '.join(video_errors))
    return result['success']


def main():
    from arx_door.runtime import close_app
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pose', type=float, nargs=4, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--scanned-manifest', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--socket')
    mode.add_argument('--replay', type=Path)
    parser.add_argument('--chunk-steps', type=int, choices=range(1, 17), default=8)
    parser.add_argument('--max-frames', type=int, default=1600)
    AppLauncher.add_app_launcher_args(parser)
    for option in ('--headless', '--enable_cameras'):
        if option not in parser._option_string_actions:
            parser.add_argument(option, action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    args.device, args.enable_cameras, args.headless, args.multi_gpu = 'cpu', True, True, False
    # This cluster exposes the same NVIDIA ICD under /etc and /usr/share.
    # Select one manifest before Kit enumerates Vulkan devices inside Slurm.
    icd = Path('/etc/vulkan/icd.d/nvidia_icd.json')
    duplicate = Path('/usr/share/vulkan/icd.d/nvidia_icd.json')
    if (os.environ.get('SLURM_JOB_ID') and icd.is_file() and duplicate.is_file()
            and not any(os.environ.get(k) for k in ('VK_DRIVER_FILES', 'VK_ICD_FILENAMES'))):
        os.environ['VK_DRIVER_FILES'] = str(icd)
    app = AppLauncher(args).app
    status = 1
    try:
        accepted = run(args)
        status = int(bool(args.replay) and not accepted)
    except Exception:
        traceback.print_exc()
    finally:
        close_app(app, status)
    return status


if __name__ == '__main__':
    raise SystemExit(main())

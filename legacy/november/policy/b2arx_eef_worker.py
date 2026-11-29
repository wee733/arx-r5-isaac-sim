"""Serve a B2ARX two-camera policy within the simulator's private job directory."""
import argparse
from multiprocessing.connection import Listener
from pathlib import Path
import sys

import numpy as np
import torch

TASK = 'Unlock and open the door while holding the knob.'


def load_groot(checkpoint, feature_sink=None):
    from gr00t.data.utils import parse_observation_gr00t
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    policy = Gr00tPolicy(embodiment_tag='NEW_EMBODIMENT', model_path=checkpoint, device='cuda')
    config = policy.get_modality_config()
    if feature_sink is not None:
        def capture(module, inputs, output):
            if feature_sink:
                return
            import torch.nn.functional as F
            feat = output['backbone_features'][0].detach().float()
            image_mask = output['image_mask'][0].bool()
            visible = output['backbone_attention_mask'][0].bool()
            parts = []
            for values, groups in ((feat[image_mask & visible], 24), (feat[~image_mask & visible], 3)):
                if not len(values):
                    raise ValueError('Expected image and text tokens from GR00T')
                reduced = F.adaptive_avg_pool2d(values[None, None], (groups, 128))[0, 0]
                parts.append(F.normalize(reduced, dim=-1) * (128 ** .5))
            feature_sink.append(torch.cat(parts).flatten().cpu().numpy())
        policy.model.backbone.register_forward_hook(capture)

    def predict(images, state):
        flat = {'annotation.human.task_description': TASK, 'state.eef': state[None, :6],
                'state.gripper': state[None, 6:7], 'state.joints': state[None, 7:]}
        for key in ('wrist', 'ego'):
            flat[f'video.{key}'] = images[key][None]
        result, _ = policy.get_action(parse_observation_gr00t(flat, config))
        return np.concatenate((result['eef'][0], result['gripper'][0]), axis=1)

    return predict


def load_molmo(checkpoint):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.molmoact2.modeling_molmoact2 import MolmoAct2Policy
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'training'))
    from b2arx_relative_actions import transform_chunk
    policy = MolmoAct2Policy.from_pretrained(checkpoint).to('cuda').eval()
    # LeRobot slices the sampled horizon before returning it. The controller owns the executed prefix.
    policy.config.n_action_steps = policy.config.chunk_size
    pre, post = make_pre_post_processors(policy.config, pretrained_path=checkpoint)

    def predict(images, state):
        batch = {'task': [TASK], 'observation.state': torch.from_numpy(state)[None]}
        for key in ('ego', 'wrist'):
            image = torch.from_numpy(np.ascontiguousarray(images[key])).permute(2, 0, 1)
            batch[f'observation.images.{key}'] = image.float()[None].div_(255)
        relative = post(policy.predict_action_chunk(pre(batch)))[0].detach().float().cpu().numpy()
        return transform_chunk(state, relative, inverse=True)

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--socket', required=True)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--model', choices=('groot', 'molmo'), default='groot')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--memory', type=Path)
    group.add_argument('--trajectory-head', type=Path)
    parser.add_argument('--executed-steps', type=int, choices=range(1, 17), default=8)
    parser.add_argument('--head-only', action='store_true')
    parser.add_argument('--trajectory-rate', type=float, default=1.)
    parser.add_argument('--residual-alpha', type=float, default=1.)
    parser.add_argument('--vl-features', action='store_true')
    parser.add_argument('--mean-vl', action='store_true')
    parser.add_argument('--memory-weight', type=float, default=.9)
    args = parser.parse_args()
    memory = None
    if args.memory:
        from b2arx_retrieval import ActionMemory
        if not 0 <= args.memory_weight <= 1:
            parser.error('memory weight must be between zero and one')
        memory = ActionMemory(args.memory, args.memory_weight)
    if args.head_only and not args.trajectory_head:
        parser.error('--head-only requires --trajectory-head')
    if args.trajectory_head:
        from b2arx_trajectory_head import TrajectoryHead
        if not (0 < args.trajectory_rate <= 1 and 0 < args.residual_alpha <= 1):
            parser.error('Trajectory rate and residual filter alpha must be in (0,1]')
        memory = TrajectoryHead(args.trajectory_head, args.executed_steps, vla_feedback=not args.head_only,
                                rate=args.trajectory_rate, residual_alpha=args.residual_alpha)
    features = [] if args.vl_features else None
    if args.vl_features and (not args.trajectory_head or args.head_only or args.model != 'groot'):
        parser.error('VL feature conditioning requires the fine-tuned GR00T and its trajectory head')
    torch.manual_seed(args.seed)
    if args.head_only:
        def predict(images, state):
            return np.zeros((16, 7), dtype=np.float32)
    else:
        predict = load_groot(args.checkpoint, features) if args.model == 'groot' else load_molmo(args.checkpoint)
    with Listener(args.socket, family='AF_UNIX') as listener, listener.accept() as connection:
        while True:
            try:
                observation = connection.recv()
            except EOFError:
                return
            if observation is None:
                return
            with torch.inference_mode():
                actions = predict(*observation)
                if features is not None:
                    condition = memory.params['center'] if args.mean_vl else features[0]
                    actions = memory.correct(*observation, actions, embedding=condition)
                elif memory is not None:
                    actions = memory.correct(*observation, actions)
            if actions.shape != (16, 7) or not np.isfinite(actions).all():
                raise ValueError(f'Invalid action chunk {actions.shape}, finite={np.isfinite(actions).all()}')
            connection.send(actions.astype(np.float32))


if __name__ == '__main__':
    main()

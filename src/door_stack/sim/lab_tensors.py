"""Isaac Lab 3 tensor, PhysX contact sensor and actuator boundaries."""


def as_torch(value):
    import torch

    if isinstance(value, torch.Tensor):
        return value
    return value.torch


def contact_force_matrix(data):
    return as_torch(data.normal_force_matrix_w)


def net_contact_forces(data):
    return as_torch(data.net_normal_forces_w)


def set_joint_position_target(asset, targets, *, joint_ids, env_ids=None):
    asset.actuators.target_command.set_position_index(
        value=targets,
        joint_ids=joint_ids,
        env_ids=env_ids,
    )

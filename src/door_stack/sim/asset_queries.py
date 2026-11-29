"""Ordered articulation channels shared by the controller, observables and recorders."""


def arm_state_names(bindings):
    joints = bindings["robot"]["joints"]
    return [*joints["arm"], joints["fingers"][0]]


def door_state_names(bindings):
    joints = bindings["door"]["joints"]
    return [joints[role] for role in ("hinge", "actuator", "latch")]


def joint_indices(asset, names):
    names = list(names)
    indices, matched = asset.find_joints(names, preserve_order=True)
    if list(matched) != names:
        raise ValueError(f"expected articulation joints {names}, resolved {matched}")
    return indices

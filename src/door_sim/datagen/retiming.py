"""Offline timing of a fixed Cartesian arc in the robot's bounded joint space."""
from xml.etree import ElementTree as ET

import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

from door_sim.env.contract import matrices


def hinge_arc(twist, center, progress):
    rotation = Rotation.from_euler('z', -36*np.asarray(progress)[:, None], degrees=True)
    return matrices(center + rotation.apply(twist[:3, 3]-center), rotation*Rotation.from_matrix(twist[:3, :3]))


def joint_speed_profile(urdf, start, twist, center):
    robot = ET.parse(urdf)
    joints = [robot.find(f"joint[@name='joint{i}']") for i in range(1, 7)]
    origins, axes, limits = [], [], []
    for joint in joints:
        origin, limit = joint.find('origin'), joint.find('limit')
        xyz = np.fromstring(origin.attrib['xyz'], sep=' ')
        rpy = np.fromstring(origin.attrib['rpy'], sep=' ')
        origins.append(matrices(xyz, Rotation.from_euler('xyz', rpy)))
        axes.append(np.fromstring(joint.find('axis').attrib['xyz'], sep=' '))
        limits.append([float(limit.attrib[k]) for k in ('lower', 'upper', 'velocity')])
    lower, upper, velocity = np.asarray(limits).T
    axes = np.asarray(axes)

    def forward(q):
        tool = np.eye(4)
        pivots, directions = [], []
        for origin, axis, rotation in zip(origins, axes, Rotation.from_rotvec(q[:,None]*axes).as_matrix(), strict=True):
            tool = tool @ origin
            pivots.append(tool[:3,3].copy())
            directions.append(tool[:3,:3] @ axis)
            tool[:3,:3] = tool[:3,:3] @ rotation
        jacobian = np.vstack((np.cross(directions, tool[:3,3]-pivots).T, np.transpose(directions)))
        return tool, jacobian

    fractions = np.linspace(0, 1, 181)
    poses = hinge_arc(twist, center, fractions)
    path = []
    q = start.astype(float).copy()
    for goal in poses:
        for _ in range(4):
            tool, jacobian = forward(q)
            orientation = Rotation.from_matrix(goal[:3,:3] @ tool[:3,:3].T).as_rotvec()
            residual = np.r_[goal[:3,3]-tool[:3,3], orientation, np.zeros(6)]
            step = lsq_linear(np.vstack((jacobian, .05*np.eye(6))), residual, bounds=(lower-q, upper-q), method='bvls')
            if not step.success:
                raise RuntimeError(step.message)
            q += step.x
        path.append(q.copy())
    demand = np.max(np.abs(np.diff(path, axis=0))/velocity, axis=1)
    length = np.r_[0., np.cumsum(demand)]
    # A trapezoid in cumulative per-axis travel time has zero endpoint speeds.
    # Allocate half the time beyond the velocity-limited minimum to the ramps.
    duration = 4.
    ramp = (duration - length[-1])/2
    if ramp <= 0 or (demand <= 0).any():
        raise RuntimeError(f'arc cannot be timed monotonically in 4 seconds (joint travel {length[-1]:.4f} s)')
    t = np.arange(1, 121)/30
    area = np.where(t < ramp, t*t/(2*ramp), t-ramp/2)
    area = np.where(t > duration-ramp, duration-ramp-(duration-t)**2/(2*ramp), area)
    return np.interp(area*length[-1]/(duration-ramp), length, fractions)

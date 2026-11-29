# Round-knob door

Load [interface.usda](interface.usda). Coordinates use metres and Z up. The default prim is `/Door`. The visual branches are payloads. The joint tree and colliders also load in a physics-only stage. [asset_spec.yaml](asset_spec.yaml) maps the three joints, grasp target, physical events, tunable attributes and appearance variants.

The closed-pose spindle is at (0.313, −0.3082, 0.928) m and the front grasp point is at (0.313, −0.3752, 0.928) m, in asset coordinates. The front normal is −Y. Positive knob joint motion rotates about asset −Y and retracts the latch. Both joint-local frames use the front-view sign of the directly exercised fixed-base workcell. The Mimic constraint couples 45 degrees of handle rotation to 16 mm of latch travel. The strip of frame around the strike pocket physically blocks the projected bolt.

Angular USD drive coefficients use degrees. To author a stiffness or damping specified per radian, multiply it by π/180. Default values, collision geometry, solver settings and Mimic gearing live in the USD layers. All door dynamics have calibration status `unmeasured_initial`.

## Provenance

The source geometry and textures were copied from the user's local door asset on 2026-09-11. The materials retain their default white laminate and polished chrome. Panel and knob variant selections provide alternate surface settings. The original mesh and texture licensing terms continue to apply.

## Independent PhysX fixture

Run `python -m door_stack.sim.door_mechanism --experience /path/to/isaaclab.python.headless.kit --spec assets/door/asset_spec.yaml --output /path/to/physx.json` with Isaac Sim 6.1's Python. The fixture holds hinge torque constant between the locked and unlocked pulls. It samples hinge angle, knob angle and bolt travel from the physics engine at 120 Hz. The result contains the input torques, every sample and each event check. It exits nonzero on a failed event.
